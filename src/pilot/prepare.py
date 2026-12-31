"""Helpers for the 00_prepare notebook (notebooks/00_prepare.py).

The notebook builds the clean Beauty dataset, item embeddings, RQ-KMeans semantic IDs and the
poisoned training data. Everything that can be checked without a GPU lives here and is unit
tested; the notebook only calls these functions in order.

The pipeline commands are the repo's own (``scripts/pipeline/*.sh`` and the Hydra commands
they wrap) plus single-GPU overrides: on Kaggle's "GPU T4 x2" the repo default
``trainer.devices=-1`` would use both GPUs.
"""

from __future__ import annotations

import csv
import glob
import hashlib
import math
import os
import subprocess
import threading
import sys
import time
from collections import deque
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

class SessionClock:
    """Wall-clock guard for the Kaggle session limit."""

    def __init__(self, limit_h: float, start: Optional[float] = None):
        self.limit_h = float(limit_h)
        self.start = time.time() if start is None else start

    def elapsed_h(self, now: Optional[float] = None) -> float:
        return ((time.time() if now is None else now) - self.start) / 3600.0

    def check(self, step: str, now: Optional[float] = None) -> float:
        """Raise before ``step`` if the session limit is already reached."""
        h = self.elapsed_h(now)
        if h >= self.limit_h:
            raise RuntimeError(f"session limit {self.limit_h} h reached ({h:.2f} h) before {step}")
        print(f"[clock] {step}: {h:.2f} h elapsed of {self.limit_h} h")
        return h


class CommandTimeout(RuntimeError):
    """``run`` killed the command after ``timeout_s`` seconds."""


def run(cmd: Sequence[str], log_path: str, cwd: Optional[str] = None,
        env: Optional[Dict[str, str]] = None, tail: int = 40,
        timeout_s: Optional[float] = None) -> None:
    """Run ``cmd``, stream its output to stdout and ``log_path``; raise if it fails.

    On failure the last ``tail`` lines are repeated in the exception message. With
    ``timeout_s`` the command is killed after that many seconds (``CommandTimeout``).
    """
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    print("$ " + " ".join(cmd), flush=True)
    last: deque = deque(maxlen=tail)
    full_env = dict(os.environ, **(env or {}))
    with open(log_path, "a", encoding="utf-8") as log:
        log.write("$ " + " ".join(cmd) + "\n")
        proc = subprocess.Popen(list(cmd), cwd=cwd, env=full_env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert proc.stdout is not None
        killed = threading.Event()

        def _kill():
            killed.set()
            proc.kill()

        timer = threading.Timer(timeout_s, _kill) if timeout_s is not None else None
        if timer:
            timer.daemon = True
            timer.start()
        try:
            for line in proc.stdout:
                sys.stdout.write(line)
                log.write(line)
                last.append(line.rstrip("\n"))
            rc = proc.wait()
        finally:
            if timer:
                timer.cancel()
    if killed.is_set():
        raise CommandTimeout(f"command killed after {timeout_s:.0f} s: {' '.join(cmd)}\n"
                             f"--- last {len(last)} lines (full log: {log_path}) ---\n" + "\n".join(last))
    if rc != 0:
        raise RuntimeError(f"command failed with exit code {rc}: {' '.join(cmd)}\n"
                           f"--- last {len(last)} lines (full log: {log_path}) ---\n" + "\n".join(last))


# ---------------------------------------------------------------------------
# Pipeline commands (same as scripts/pipeline/*.sh, plus single-GPU overrides)
# ---------------------------------------------------------------------------

EMBED_OVERRIDES = ["trainer.devices=1"]  # sem_embeds_inference_flat already uses precision 32
RKMEANS_TRAIN_OVERRIDES = ["trainer.devices=1", "trainer.precision=32",
                           "trainer.strategy=auto", "trainer.sync_batchnorm=false"]
RKMEANS_INFER_OVERRIDES = ["trainer.devices=1", "trainer.precision=32"]
SID_LEVELS = 3
SID_WIDTH = 256
EMBEDDING_DIM = 2048  # flan-t5-xl


ACCELERATORS = ("gpu", "cpu")


def accelerator_overrides(accelerator: str) -> List[str]:
    """Extra Hydra overrides for the notebook's ACCELERATOR parameter.

    ``gpu``: none (the configs already use ``accelerator: gpu``). ``cpu``: run on CPU; the
    precision is already 32 everywhere (config or the overrides above), and the repo's batch
    sizes are kept, so the configuration is otherwise unchanged.
    """
    if accelerator not in ACCELERATORS:
        raise ValueError(f"ACCELERATOR must be one of {ACCELERATORS}, got {accelerator!r}")
    return ["trainer.accelerator=cpu"] if accelerator == "cpu" else []


def progress_overrides(total_items: int, every_n_batches: int, every_s: float = 60.0) -> List[str]:
    """Hydra flags that add the PredictProgress callback (items/min, ETA) to a predict run."""
    key = "+callbacks.pilot_progress"
    return [f"{key}._target_=src.pilot.callbacks.PredictProgress",
            f"{key}.total_items={int(total_items)}",
            f"{key}.every_n_batches={int(every_n_batches)}",
            f"{key}.every_s={float(every_s)}"]


def embed_commands(data_dir: str, run_dir: str, out_pt: str,
                   extra: Sequence[str] = ()) -> List[List[str]]:
    """``embed_items.sh``: flan-t5-xl embeddings of items/ text, merged into ``out_pt``."""
    return [
        [sys.executable, "-m", "src.inference", "experiment=sem_embeds_inference_flat",
         f"data_dir={data_dir}", f"hydra.run.dir={run_dir}",
         "callbacks.pickle_writer.should_merge_files_on_main=false",
         *EMBED_OVERRIDES, *extra],
        [sys.executable, "-m", "scripts.merge_predictions", "embeddings",
         os.path.join(run_dir, "pickle"), out_pt],
    ]


def _sid_common(data_dir: str, emb_pt: str, embedding_dim: int) -> List[str]:
    return [f"data_dir={data_dir}", f"embedding_path='{emb_pt}'", f"embedding_dim={embedding_dim}",
            f"num_hierarchies={SID_LEVELS}", f"codebook_width={SID_WIDTH}"]


def sid_train_command(data_dir: str, emb_pt: str, run_dir: str,
                      embedding_dim: int = EMBEDDING_DIM, extra: Sequence[str] = ()) -> List[str]:
    """``train_sid.sh`` step 1: train RQ-KMeans (seed: the config default, 42)."""
    return [sys.executable, "-m", "src.train", "experiment=rkmeans_train_flat",
            *_sid_common(data_dir, emb_pt, embedding_dim),
            f"hydra.run.dir={run_dir}/train",
            f"callbacks.model_checkpoint.dirpath={run_dir}/train/checkpoints",
            *RKMEANS_TRAIN_OVERRIDES, *extra]


def latest_checkpoint(ckpt_dir: str) -> str:
    """Newest ``*.ckpt`` in ``ckpt_dir`` (as ``ls -t | head -1`` in train_sid.sh)."""
    paths = glob.glob(os.path.join(ckpt_dir, "*.ckpt"))
    if not paths:
        raise FileNotFoundError(f"no checkpoint in {ckpt_dir}")
    return max(paths, key=os.path.getmtime)


def sid_infer_commands(data_dir: str, emb_pt: str, run_dir: str, ckpt: str, out_pt: str,
                       embedding_dim: int = EMBEDDING_DIM,
                       extra: Sequence[str] = ()) -> List[List[str]]:
    """``train_sid.sh`` steps 2-3: assign codes, merge into the [4, N] semantic-ID table."""
    return [
        [sys.executable, "-m", "src.inference", "experiment=rkmeans_inference_flat",
         *_sid_common(data_dir, emb_pt, embedding_dim), f"ckpt_path='{ckpt}'",
         f"hydra.run.dir={run_dir}/infer",
         "callbacks.pickle_writer.should_merge_files_on_main=false",
         *RKMEANS_INFER_OVERRIDES, *extra],
        [sys.executable, "-m", "scripts.merge_predictions", "sids",
         os.path.join(run_dir, "infer", "pickle"), out_pt],
    ]


def poison_command(clean_dir: str, out_dir: str, strategy: str, seed: int) -> List[str]:
    """The repo's ``poison.sh`` (bandwagon, 1% by default, then the forget/retain split)."""
    return ["bash", "scripts/pipeline/poison.sh", clean_dir, out_dir, strategy, str(seed)]


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


def sid_table_report(path: str, n_items: int, levels: int = SID_LEVELS + 1,
                     width: int = SID_WIDTH) -> Dict:
    """Shape and sanity checks of the semantic-ID table (``errors`` empty = OK).

    Expected: shape [levels, n_items]; the RQ-KMeans codes (all but the last row) in
    [0, width); every item's full ID (column) unique thanks to the de-duplication digit.
    """
    import torch

    t = torch.load(path, map_location="cpu")
    shape = list(t.shape)
    errors = []
    if shape != [levels, n_items]:
        errors.append(f"shape {shape}, expected {[levels, n_items]}")
        return {"shape": shape, "errors": errors}
    codes = t[:-1]
    if int(codes.min()) < 0 or int(codes.max()) >= width:
        errors.append(f"codes outside [0, {width}): min {int(codes.min())}, max {int(codes.max())}")
    n_unique = len({tuple(col) for col in t.t().tolist()})
    if n_unique != n_items:
        errors.append(f"{n_items - n_unique} duplicate semantic IDs")
    n_prefix = len({tuple(col) for col in codes.t().tolist()})
    return {"shape": shape, "dtype": str(t.dtype), "unique_ids": n_unique,
            "unique_code_prefixes": n_prefix, "max_dedup_digit": int(t[-1].max()),
            "codes_used_per_level": [len(set(row)) for row in codes.tolist()],
            "errors": errors}


def read_split(split_dir: str) -> Dict[int, Tuple[str, List[int]]]:
    """``user_id -> (shard file name, sequence)`` of one split (GZIP TFRecords)."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import tensorflow as tf

    rows: Dict[int, Tuple[str, List[int]]] = {}
    for path in sorted(glob.glob(os.path.join(split_dir, "*.tfrecord.gz"))):
        for rec in tf.data.TFRecordDataset(path, compression_type="GZIP"):
            fe = tf.train.Example.FromString(rec.numpy()).features.feature
            uid = int(fe["user_id"].int64_list.value[0])
            if uid in rows:
                raise ValueError(f"user {uid} appears twice in {split_dir}")
            rows[uid] = (os.path.basename(path), list(fe["sequence_data"].int64_list.value))
    return rows


def expected_n_spam(ratio: float, n_clean: int) -> int:
    """Number of fake users ``bandwagon.py`` adds: ``ratio`` of the poisoned training set."""
    return math.ceil(ratio * n_clean / max(1.0 - ratio, 1e-9))


def labels_and_checks(clean_dir: str, poisoned_dir: str, manifest: Dict,
                      spam_shard_prefix: str = "data_spam_") -> Tuple[List[Tuple[int, int]], List[str]]:
    """``(user_id, is_fake)`` for every poisoned-training user, and cross-check errors.

    Labels come from ``manifest["spam_user_ids"]``. Cross-checks: fake users are exactly the
    users added to training (and only in ``data_spam_*`` shards); real users and their
    sequences are unchanged; fake ids are contiguous after the largest clean id; the count
    matches the manifest and the bandwagon ratio; fake users are absent from evaluation/testing.
    """
    clean = read_split(os.path.join(clean_dir, "training"))
    poisoned = read_split(os.path.join(poisoned_dir, "training"))
    fake = {int(u) for u in manifest["spam_user_ids"]}
    errors = []

    added = set(poisoned) - set(clean)
    if added != fake:
        errors.append(f"users added to training ({len(added)}) != manifest spam_user_ids ({len(fake)})")
    missing = set(clean) - set(poisoned)
    if missing:
        errors.append(f"{len(missing)} real users missing from poisoned training")
    changed = [u for u in clean if u in poisoned and poisoned[u][1] != clean[u][1]]
    if changed:
        errors.append(f"{len(changed)} real users have a changed training sequence")
    wrong_shard = [u for u, (shard, _) in poisoned.items()
                   if (u in fake) != shard.startswith(spam_shard_prefix)]
    if wrong_shard:
        errors.append(f"{len(wrong_shard)} users in the wrong shard type (spam vs clean)")
    if len(fake) != manifest.get("n_spam_users"):
        errors.append(f"{len(fake)} spam ids, manifest n_spam_users {manifest.get('n_spam_users')}")
    max_clean = max(clean)
    if manifest.get("max_clean_user_id") != max_clean:
        errors.append(f"manifest max_clean_user_id {manifest.get('max_clean_user_id')}, actual {max_clean}")
    if fake and sorted(fake) != list(range(max_clean + 1, max_clean + 1 + len(fake))):
        errors.append("spam ids are not contiguous right after the largest clean id")
    want = expected_n_spam(float(manifest["poisoning_ratio"]), len(clean))
    if len(fake) != want:
        errors.append(f"{len(fake)} fake users, expected ceil(ratio * n / (1 - ratio)) = {want}")
    for split in ("evaluation", "testing"):
        leaked = fake & set(read_split(os.path.join(poisoned_dir, split)))
        if leaked:
            errors.append(f"{len(leaked)} fake users appear in {split}/")

    labels = [(u, int(u in fake)) for u in sorted(poisoned)]
    return labels, errors


def write_labels_csv(labels: Iterable[Tuple[int, int]], path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["user_id", "is_fake"])
        w.writerows(labels)


# ---------------------------------------------------------------------------
# Provenance and summary
# ---------------------------------------------------------------------------


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def file_hashes(root: str, exclude: Sequence[str] = ()) -> List[Tuple[str, int, str]]:
    """``(relative path, size, sha256)`` of every file under ``root``, sorted by path."""
    out = []
    for dirpath, _, files in os.walk(root):
        for name in files:
            path = os.path.join(dirpath, name)
            rel = os.path.relpath(path, root)
            if rel in exclude:
                continue
            out.append((rel, os.path.getsize(path), sha256_file(path)))
    return sorted(out)


def write_versions(path: str, header: Dict[str, str], pip_freeze: str,
                   hashes: Sequence[Tuple[str, int, str]]) -> None:
    """versions.txt: run facts, pip freeze, and the hash of every output file."""
    with open(path, "w", encoding="utf-8") as f:
        for k, v in header.items():
            f.write(f"# {k}: {v}\n")
        f.write("\n## pip freeze\n" + pip_freeze.rstrip("\n") + "\n")
        f.write("\n## files (relative path, size_bytes, sha256)\n")
        for rel, size, digest in hashes:
            f.write(f"{rel}\t{size}\t{digest}\n")


def summary_block(results: Dict[str, Dict]) -> str:
    """The SUMMARY printed by the last cell: one line per check with PASS/FAIL."""
    lines = ["=" * 30 + " SUMMARY " + "=" * 30]
    ok = True
    for name, r in results.items():
        passed = bool(r.get("pass"))
        ok &= passed
        lines.append(f"{'PASS' if passed else 'FAIL'}  {name:12s} {r.get('detail', '')}")
    lines.append(f"OVERALL: {'PASS' if ok else 'FAIL'}")
    lines.append("=" * 69)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Resume from a previous 00_prepare output (attached as notebook input)
# ---------------------------------------------------------------------------

INPUT_ROOT = "/kaggle/input"
RESUME_FILES = ("beauty_sid.pt", "beauty_emb.pt", "sid_codebook.ckpt", "beauty_report.json")
# Report fields that must be equal between the previous build and the rebuild.
REPORT_KEYS = ("counts", "split_interactions", "split_rows", "raw_reviews", "kcore_filter_was_noop",
               "sequence_length", "users_truncated_in_testing", "items_missing",
               "example_item_text", "content_sha256")


def find_previous_output(input_root: str = INPUT_ROOT) -> Optional[str]:
    """Directory of an attached previous output (the one holding ``beauty_sid.pt``), or None.

    Raises if several are attached or if one of ``RESUME_FILES`` is missing next to it.
    """
    hits = glob.glob(os.path.join(input_root, "**", "beauty_sid.pt"), recursive=True)
    dirs = sorted({os.path.dirname(h) for h in hits})
    if not dirs:
        return None
    if len(dirs) > 1:
        raise RuntimeError(f"several previous outputs attached ({dirs}); attach only one")
    missing = [f for f in RESUME_FILES if not os.path.isfile(os.path.join(dirs[0], f))]
    if missing:
        raise RuntimeError(f"previous output {dirs[0]} lacks {missing}")
    return dirs[0]


def embeddings_report(path: str, n_items: int, dim: int = EMBEDDING_DIM) -> Dict:
    """Checks of a merged embeddings file: shape [n_items, dim], ids 0..n-1, finite values."""
    import torch

    emb = torch.load(path, map_location="cpu")
    E, ids = emb["embeddings"], emb["item_ids"]
    errors = []
    if tuple(E.shape) != (n_items, dim):
        errors.append(f"embeddings shape {tuple(E.shape)}, expected ({n_items}, {dim})")
    if ids.tolist() != list(range(n_items)):
        errors.append("item ids are not 0..N-1 in order")
    if not torch.isfinite(E).all():
        errors.append("non-finite values in the embeddings")
    return {"shape": list(E.shape), "dtype": str(E.dtype), "errors": errors}


def sid_expectation_errors(report: Dict, expected: Dict) -> List[str]:
    """Differences between a ``sid_table_report`` and expected values (e.g. from the run that
    built the table)."""
    return [f"{k}: {report.get(k)!r}, expected {v!r}" for k, v in expected.items() if report.get(k) != v]


def compare_build_reports(previous: Dict, current: Dict) -> Tuple[List[str], List[str]]:
    """``(errors, compared)``: report fields (``REPORT_KEYS`` and the raw-file records) that
    differ between the previous build and the rebuild, and the fields that were compared.

    A field missing from the previous report is skipped (older reports lack some fields);
    ``counts`` and the raw-file records must be present in both.
    """
    errors, compared = [], []
    for key in REPORT_KEYS:
        if key not in previous:
            if key == "counts":
                errors.append("previous report has no counts")
            continue
        compared.append(key)
        if previous[key] != current.get(key):
            errors.append(f"{key}: previous {previous[key]!r}, rebuild {current.get(key)!r}")
    prev_files = {r["file"]: (r["size_bytes"], r["sha256"]) for r in previous.get("files", [])}
    cur_files = {r["file"]: (r["size_bytes"], r["sha256"]) for r in current.get("files", [])}
    if not prev_files:
        errors.append("previous report has no raw-file records")
    else:
        compared.append("files")
        if prev_files != cur_files:
            errors.append(f"raw files: previous {prev_files}, rebuild {cur_files}")
    return errors, compared


def sid_tables_equal(path_a: str, path_b: str) -> bool:
    import torch

    a, b = torch.load(path_a, map_location="cpu"), torch.load(path_b, map_location="cpu")
    return a.shape == b.shape and bool(torch.equal(a, b))


def tar_dir(src_dir: str, tar_path: str) -> str:
    """Single-file copy of ``src_dir`` (plain tar; the TFRecords are already GZIP), written
    atomically so a stopped run leaves either the old or the new archive."""
    import tarfile

    tmp = tar_path + ".part"
    with tarfile.open(tmp, "w") as tar:
        tar.add(src_dir, arcname=os.path.basename(os.path.normpath(src_dir)))
    os.replace(tmp, tar_path)
    return tar_path
