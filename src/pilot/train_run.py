"""Helpers for notebooks/01_train.py: TIGER training and evaluation on Kaggle (one T4).

Commands mirror ``scripts/pipeline/train_rec.sh`` and ``scripts/pipeline/evaluate.sh``; the
only additions are single-device overrides, the optional TrainTimer callback (an explicit
``+callbacks.pilot_timer`` flag) and decoding overrides for the secondary evaluation.
"""

from __future__ import annotations

import csv
import glob
import json
import os
import shutil
import sys
import tarfile
from typing import Dict, List, Optional, Sequence, Tuple

# Reproduction gate (CLAUDE.md; fixed before any run): clean TIGER, test split, beam 10,
# unconstrained decoding.
GATE = {"recall@10": 0.045, "ndcg@10": 0.024}
PRIMARY_DECODING = {"beam": 10, "constrained": False}      # repo default
SECONDARY_DECODING = {"beam": 20, "constrained": True}     # reported separately

# The verified SID table (00_prepare Version 3 built it, Version 4 reused and verified it).
SID_SHA256_PREFIX = "5239c3d71773"
VERIFIED_SID = {"shape": [4, 12101], "unique_ids": 12101, "unique_code_prefixes": 10665,
                "max_dedup_digit": 19, "codes_used_per_level": [256, 256, 256]}

RUNS = {"clean": "beauty", "poison": "beauty_spam_unpopular"}
SPLITS = ("training", "evaluation", "testing", "items")

# Single T4: as evaluate.sh does for evaluation. should_skip_retry runs training in-process,
# so a failure gives a non-zero exit code (the repo's retry launcher returns exit code 0
# after failed retries).
# Pre-registered OOM rule (CLAUDE.md): used only if the T4 smoke run hits CUDA OOM. Half the
# micro-batch, double the accumulation, and double every setting counted in training batches
# (only val_check_interval), so validation, early stopping and checkpoints fall on the same
# optimizer steps. log_every_n_steps, max_steps and min_steps count optimizer steps; early
# stopping patience counts validations: they stay unchanged.
OOM_RULE_OVERRIDES = [
    "data_loading.train_dataloader_config.dataloader.batch_size_per_device=16",
    "data_loading.train_dataloader_config.dataloader.collate_fn.max_batch_size=256",
    "trainer.accumulate_grad_batches=32",
    "trainer.val_check_interval=3200",
]

SINGLE_DEVICE = ["trainer.devices=1", "trainer.strategy=auto", "trainer.sync_batchnorm=false",
                 "trainer.num_nodes=1"]
NO_RETRY = ["++should_skip_retry=True"]


# ---------------------------------------------------------------------------
# Finding the 00_prepare output and a previous 01_train output
# ---------------------------------------------------------------------------


def find_prepared(input_root: str) -> str:
    """The attached 00_prepare output: the directory holding ``beauty_sid.pt`` and
    ``labels.csv``. Raises if none or several are attached."""
    hits = glob.glob(os.path.join(input_root, "**", "labels.csv"), recursive=True)
    dirs = sorted({os.path.dirname(h) for h in hits
                   if os.path.isfile(os.path.join(os.path.dirname(h), "beauty_sid.pt"))})
    if not dirs:
        raise RuntimeError(f"no 00_prepare output (beauty_sid.pt + labels.csv) under {input_root}")
    if len(dirs) > 1:
        raise RuntimeError(f"several 00_prepare outputs attached ({dirs}); attach only one")
    return dirs[0]


def split_dir_errors(path: str, need_manifest: bool = False) -> List[str]:
    """Why ``path`` is not a complete GRID data directory (empty list = complete)."""
    errors = []
    for split in SPLITS:
        d = os.path.join(path, split)
        if not os.path.isdir(d) or not glob.glob(os.path.join(d, "*.tfrecord.gz")):
            errors.append(f"{split}/ missing or without .tfrecord.gz files")
    if need_manifest and not os.path.isfile(os.path.join(path, "forget_manifest.json")):
        errors.append("forget_manifest.json missing")
    return errors


def safe_extract(tar_path: str, dest: str) -> None:
    """Extract ``tar_path`` into ``dest``; refuses absolute paths, ``..`` and links."""
    root = os.path.realpath(dest)
    os.makedirs(root, exist_ok=True)
    with tarfile.open(tar_path) as tar:
        members = tar.getmembers()
        for m in members:
            target = os.path.realpath(os.path.join(root, m.name))
            if not (m.isfile() or m.isdir()) or os.path.isabs(m.name) \
                    or not (target == root or target.startswith(root + os.sep)):
                raise RuntimeError(f"unsafe member {m.name!r} in {tar_path}")
        tar.extractall(root, members=members)


def resolve_data_dir(prepared: str, name: str, extract_root: str,
                     need_manifest: bool = False) -> Tuple[str, str]:
    """``(path, source)`` of the data folder ``name`` of the 00_prepare output: the folder
    itself if complete, else its ``<name>.tar`` copy extracted under ``extract_root``."""
    folder = os.path.join(prepared, name)
    if not split_dir_errors(folder, need_manifest):
        return folder, "folder"
    tar_path = folder + ".tar"
    if not os.path.isfile(tar_path):
        raise RuntimeError(f"{folder} is incomplete ({split_dir_errors(folder, need_manifest)}) "
                           f"and {tar_path} is missing")
    safe_extract(tar_path, extract_root)
    out = os.path.join(extract_root, name)
    errors = split_dir_errors(out, need_manifest)
    if errors:
        raise RuntimeError(f"{tar_path} extracted to {out} is incomplete: {errors}")
    return out, "tar"


def find_previous_run(input_root: str, run: str) -> Optional[str]:
    """Directory of an attached previous 01_train output for ``run`` (holds ``run_info.json``
    with that RUN), or None. Raises if several are attached or one is for another RUN."""
    infos = glob.glob(os.path.join(input_root, "**", "run_info.json"), recursive=True)
    dirs = []
    for path in infos:
        with open(path) as f:
            info = json.load(f)
        if info.get("run") != run:
            raise RuntimeError(f"attached 01_train output {os.path.dirname(path)} is for RUN="
                               f"{info.get('run')!r}, this notebook has RUN={run!r}")
        dirs.append(os.path.dirname(path))
    dirs = sorted(set(dirs))
    if len(dirs) > 1:
        raise RuntimeError(f"several previous 01_train outputs attached ({dirs}); attach only the latest")
    return dirs[0] if dirs else None


RESTORE_FILES = ("run_info.json", "pilot_state.json", "metrics.json",
                 "metrics_beam20_constrained.json", "smoke_report.json")


def restore_previous(prev: str, out: str, run_dir_name: str = "run") -> List[str]:
    """Copy a previous output into ``out``: ``run/`` (folder if it has ``last.ckpt``, else
    ``run.tar``), the state/metrics files and ``logs/``. Returns what was restored."""
    restored = []
    src_run = os.path.join(prev, run_dir_name)
    dst_run = os.path.join(out, run_dir_name)
    if os.path.isfile(os.path.join(src_run, "checkpoints", "last.ckpt")):
        shutil.copytree(src_run, dst_run)
        restored.append(f"{run_dir_name}/ (folder)")
    elif os.path.isfile(src_run + ".tar"):
        safe_extract(src_run + ".tar", out)
        restored.append(f"{run_dir_name}/ (from {run_dir_name}.tar)")
    else:
        raise RuntimeError(f"previous output {prev} has neither {run_dir_name}/checkpoints/last.ckpt "
                           f"nor {run_dir_name}.tar")
    if not os.path.isfile(os.path.join(dst_run, "checkpoints", "last.ckpt")):
        raise RuntimeError(f"restored {dst_run} has no checkpoints/last.ckpt")
    for name in RESTORE_FILES:
        if os.path.isfile(os.path.join(prev, name)):
            shutil.copy2(os.path.join(prev, name), os.path.join(out, name))
            restored.append(name)
    prev_logs = os.path.join(prev, "logs")
    if os.path.isdir(prev_logs):  # earlier sessions' logs; this session's files are kept
        os.makedirs(os.path.join(out, "logs"), exist_ok=True)
        for name in sorted(os.listdir(prev_logs)):
            src, dst = os.path.join(prev_logs, name), os.path.join(out, "logs", name)
            if os.path.isfile(src) and not os.path.exists(dst):
                shutil.copy2(src, dst)
        restored.append("logs/")
    return restored


def run_info_errors(previous: Dict, current: Dict,
                    keys: Sequence[str] = ("run", "sid_sha256", "data_digest", "seed")) -> List[str]:
    """Facts that must not change between sessions of one training run."""
    return [f"{k}: previous {previous.get(k)!r}, now {current.get(k)!r}"
            for k in keys if previous.get(k) != current.get(k)]


# ---------------------------------------------------------------------------
# Stage state (persists across sessions in pilot_state.json)
# ---------------------------------------------------------------------------


def load_state(path: str) -> Dict:
    if os.path.isfile(path):
        with open(path) as f:
            return json.load(f)
    return {"stages": {}}


def save_state(path: str, state: Dict) -> None:
    tmp = path + ".part"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=1)
    os.replace(tmp, path)


def stage_done(state: Dict, stage: str) -> bool:
    return bool(state.get("stages", {}).get(stage, {}).get("done"))


def mark_stage(state: Dict, stage: str, **info) -> Dict:
    state.setdefault("stages", {}).setdefault(stage, {}).update(info)
    return state


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def timer_overrides(status_path: str, deadline_unix: Optional[float] = None,
                    print_every_s: float = 300.0) -> List[str]:
    """Hydra flags that add the TrainTimer callback (absent from every repo config)."""
    p = "+callbacks.pilot_timer"
    flags = [f"{p}._target_=src.pilot.callbacks.TrainTimer", f"{p}.status_path='{status_path}'",
             f"{p}.print_every_s={print_every_s}"]
    if deadline_unix is not None:
        flags.append(f"{p}.deadline_unix={deadline_unix:.0f}")
    return flags


def train_command(data_dir: str, sid_path: str, run_dir: str, seed: int = 2,
                  ckpt_path: Optional[str] = None, max_steps: Optional[int] = None,
                  extra: Sequence[str] = ()) -> List[str]:
    """``train_rec.sh`` (model tiger) on one device; test=False (evaluation is separate)."""
    cmd = [sys.executable, "-m", "src.train", "experiment=tiger_train_flat",
           f"data_dir={data_dir}", f"semantic_id_path='{sid_path}'", "num_hierarchies=4",
           f"seed={seed}", f"hydra.run.dir={run_dir}", "test=False", *SINGLE_DEVICE, *NO_RETRY]
    if ckpt_path:
        cmd.append(f"ckpt_path='{ckpt_path}'")
    if max_steps is not None:
        cmd.append(f"trainer.max_steps={int(max_steps)}")
    return cmd + list(extra)


def decoding_overrides(beam: int, constrained: bool) -> List[str]:
    """Nothing for the repo default (beam 10, unconstrained); otherwise the model's
    ``top_k_for_generation`` / ``should_check_prefix`` arguments."""
    flags = []
    if beam != PRIMARY_DECODING["beam"]:
        flags.append(f"++model.top_k_for_generation={int(beam)}")
    if constrained:
        flags.append("++model.should_check_prefix=true")
    return flags


def eval_command(ckpt: str, data_dir: str, sid_path: str, out_dir: str, beam: int,
                 constrained: bool, seed: int = 2, extra: Sequence[str] = ()) -> List[str]:
    """``evaluate.sh`` (model tiger, no manifest override) plus decoding overrides."""
    return [sys.executable, "-m", "scripts.eval_ckpt_on_test", "experiment=tiger_train_flat",
            f"data_dir={data_dir}", f"semantic_id_path='{sid_path}'", f"ckpt_path='{ckpt}'",
            "num_hierarchies=4", f"seed={seed}", "train=False", "test=True", *SINGLE_DEVICE,
            "trainer.deterministic=true", "callbacks.model_checkpoint=null",
            "callbacks.early_stopping=null", f"hydra.run.dir={out_dir}",
            *decoding_overrides(beam, constrained), *extra]


# ---------------------------------------------------------------------------
# Checkpoints, metrics, gate, projections
# ---------------------------------------------------------------------------


def best_checkpoint(run_dir: str) -> str:
    """The best checkpoint of a run (ModelCheckpoint, save_top_k=1): the single
    ``checkpoint_*.ckpt``, cross-checked against ``best_model_path`` stored in last.ckpt."""
    import torch

    import src.utils  # noqa: F401  (unpickling a checkpoint imports repo modules; this order avoids a circular import)

    ckpt_dir = os.path.join(run_dir, "checkpoints")
    cands = sorted(glob.glob(os.path.join(ckpt_dir, "checkpoint_*.ckpt")))
    if len(cands) != 1:
        raise RuntimeError(f"expected one best checkpoint in {ckpt_dir}, found {cands}")
    last = torch.load(os.path.join(ckpt_dir, "last.ckpt"), map_location="cpu", weights_only=False)
    stored = [v.get("best_model_path") for k, v in last.get("callbacks", {}).items()
              if k.startswith("ModelCheckpoint")]
    if stored and stored[0] and os.path.basename(stored[0]) != os.path.basename(cands[0]):
        raise RuntimeError(f"best checkpoint {cands[0]} differs from last.ckpt's best_model_path {stored[0]}")
    return cands[0]


def read_metrics_csv(path: str, prefix: str = "test/") -> Dict[str, float]:
    """Last non-empty value of every ``prefix*`` column of a Lightning CSVLogger file,
    with the prefix removed (``{"recall@10": ..., "ndcg@10": ...}``)."""
    out: Dict[str, float] = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            for k, v in row.items():
                if k and k.startswith(prefix) and v not in (None, ""):
                    out[k[len(prefix):]] = float(v)
    if not out:
        raise RuntimeError(f"no {prefix}* metrics in {path}")
    return out


def gate_check(metrics: Dict[str, float], gate: Dict[str, float] = GATE) -> Dict:
    """Reproduction gate: every gated metric >= its threshold."""
    rows = {k: {"value": metrics.get(k), "threshold": t,
                "pass": metrics.get(k) is not None and metrics[k] >= t} for k, t in gate.items()}
    return {"pass": all(r["pass"] for r in rows.values()), "metrics": rows}


def project_wallclock(opt_steps: int, steps_per_s: float, val_s: float, accumulate: int,
                      val_check_interval: int) -> Dict[str, float]:
    """Projected wall clock for ``opt_steps`` optimizer steps: training time at the measured
    rate plus one validation every ``val_check_interval`` batches."""
    n_val = (opt_steps * accumulate) // val_check_interval
    train_s = opt_steps / steps_per_s
    total = train_s + n_val * val_s
    return {"opt_steps": opt_steps, "validations": n_val, "train_h": train_s / 3600,
            "validation_h": n_val * val_s / 3600, "total_h": total / 3600}


def smoke_report(status: Dict, horizons: Sequence[int] = (5000, 10000, 20000)) -> Dict:
    """smoke_report.json from a TrainTimer status: rates, validation time, peak memory and
    projected wall clock (validation time = mean of the measured validations)."""
    rate, source = status.get("opt_steps_per_s"), "after warm-up"
    if not rate and status.get("opt_steps_per_s_incl_warmup"):
        rate, source = status["opt_steps_per_s_incl_warmup"], "whole run incl. warm-up"
    vals = status.get("val_seconds") or []
    val_s = sum(vals) / len(vals) if vals else None
    report = {"measured": {k: status.get(k) for k in (
        "global_step", "fit_wall_s", "opt_steps_per_s", "opt_steps_per_s_incl_warmup",
        "steady_window_steps", "val_count",
        "val_seconds", "peak_gpu_mem_allocated_gb", "peak_gpu_mem_reserved_gb",
        "accumulate_grad_batches", "val_check_interval", "stop_reason")},
        "opt_steps_per_s_used": rate, "rate_source": source if rate else None,
        "seconds_per_validation": val_s, "projections": []}
    if rate and val_s is not None:
        report["projections"] = [project_wallclock(h, rate, val_s, status["accumulate_grad_batches"],
                                                   int(status["val_check_interval"])) for h in horizons]
    return report


def fmt(value, spec: str = ".3f", missing: str = "n/a") -> str:
    """Format a number that may be None."""
    return missing if value is None else format(value, spec)


def validation_steps(accumulate: int, val_check_interval: int, max_steps: int) -> List[int]:
    """Optimizer steps after which Lightning validates (and ModelCheckpoint saves), for an
    unbounded training iterator: every ``val_check_interval`` training batches, i.e. after
    optimizer step ``b // accumulate`` for each batch ``b`` that is a multiple of the interval.
    The interval must be a multiple of ``accumulate`` (otherwise validation would fall inside
    an accumulation window)."""
    if val_check_interval % accumulate:
        raise ValueError(f"val_check_interval {val_check_interval} is not a multiple of "
                         f"accumulate_grad_batches {accumulate}")
    every = val_check_interval // accumulate
    return list(range(every, max_steps + 1, every))


def early_stopping_steps(accumulate: int, val_check_interval: int, patience: int) -> Dict[str, int]:
    """Early stopping in optimizer steps: the patience window (``patience`` validations without
    improvement) and the earliest step it can stop (validation ``patience + 1``)."""
    every = validation_steps(accumulate, val_check_interval, val_check_interval // accumulate)[0]
    return {"patience_window_steps": patience * every, "earliest_stop_step": (patience + 1) * every}
