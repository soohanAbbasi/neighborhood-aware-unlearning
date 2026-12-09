"""Helpers for the Kaggle notebooks in ``kaggle/`` (GPU check, data layout, resume, reports).

Only the standard library is imported at module level, so this module can be imported
before the pinned packages are installed. ``torch`` is imported lazily where needed.
Nothing here is used by the original training or evaluation code.
"""

from __future__ import annotations

import glob
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

# Beauty (P5 5-core, as used by GRID/NAU). Users and interactions refer to the full
# sequences (testing split); items to the catalog.
EXPECTED_COUNTS = {"users": 22363, "items": 12101, "interactions": 198502}

# Canonical split folder names read by the repo configs -> accepted aliases.
SPLIT_ALIASES: Dict[str, Tuple[str, ...]] = {
    "training": ("training", "train"),
    "evaluation": ("evaluation", "validation", "valid", "val"),
    "testing": ("testing", "test"),
    "items": ("items", "item"),
}

GATE_RECALL_AT_10 = 0.045
GATE_NDCG_AT_10 = 0.024


# ---- GPU / environment ----------------------------------------------------------------
def check_gpu(device_name: Optional[str], arch_list: Sequence[str]) -> None:
    """Raise ``RuntimeError`` unless the GPU is a T4 and ``sm_75`` is in the torch build."""
    if not device_name:
        raise RuntimeError(
            "No CUDA GPU visible. In Kaggle: Settings -> Accelerator -> 'GPU T4 x2' "
            "(this pilot targets T4 only), then restart the session."
        )
    if "T4" not in device_name:
        raise RuntimeError(
            f"GPU is '{device_name}', not a Tesla T4. This pilot targets Kaggle T4 only "
            "(do not use P100). Settings -> Accelerator -> 'GPU T4 x2', then restart."
        )
    if "sm_75" not in list(arch_list):
        raise RuntimeError(
            f"The installed torch build has no sm_75 kernels (arch list: {list(arch_list)}). "
            "It cannot run on a T4. Install a torch build that includes sm_75."
        )


def pip_install_command(
    packages: Sequence[str], constraints_file: Optional[str] = None, python: str = sys.executable
) -> List[str]:
    """``pip install`` command; with a constraints file that pins the preinstalled torch."""
    cmd = [python, "-m", "pip", "install", "-q", "--no-input"]
    if constraints_file:
        cmd += ["-c", constraints_file]
    return cmd + list(packages)


def torch_is_usable(version: str, min_version: Tuple[int, int] = (2, 4)) -> bool:
    """True for torch versions >= ``min_version`` (e.g. '2.6.0+cu124' -> True)."""
    parts = version.split("+")[0].split(".")
    try:
        major, minor = int(parts[0]), int(parts[1])
    except (IndexError, ValueError):
        return False
    return (major, minor) >= min_version


class SessionClock:
    """Wall clock since the session started (Kaggle counts GPU quota by session time)."""

    def __init__(self, start: Optional[float] = None, clock: Callable[[], float] = time.time):
        self._clock = clock
        self.start = clock() if start is None else start

    def elapsed_seconds(self) -> float:
        return self._clock() - self.start

    def elapsed_hours(self) -> float:
        return self.elapsed_seconds() / 3600.0

    def report(self, label: str) -> str:
        s = int(self.elapsed_seconds())
        msg = f"[GPU time] {label}: {s // 3600:d}h{(s % 3600) // 60:02d}m{s % 60:02d}s elapsed in this session"
        print(msg, flush=True)
        return msg


# ---- data layout ----------------------------------------------------------------------
def _find_alias(dataset_dir: str, canonical: str) -> Optional[str]:
    for alias in SPLIT_ALIASES[canonical]:
        if os.path.isdir(os.path.join(dataset_dir, alias)):
            return alias
    return None


def find_dataset_dir(root: str, name: str = "beauty") -> str:
    """Directory called ``name`` (any case) under ``root`` that holds a training and an
    items split (any accepted alias). The shortest such path wins."""
    hits: List[str] = []
    for dirpath, dirnames, _ in os.walk(root, followlinks=False):
        if os.path.basename(dirpath).lower() == name.lower():
            if _find_alias(dirpath, "training") and _find_alias(dirpath, "items"):
                hits.append(dirpath)
    if not hits:
        raise FileNotFoundError(f"no '{name}' folder with training/items splits under {root}")
    return sorted(hits, key=lambda p: (p.count(os.sep), p))[0]


def fix_split_names(dataset_dir: str) -> Dict[str, str]:
    """Create relative symlinks ``<canonical> -> <alias>`` where only an alias exists.

    Returns ``{canonical: alias}`` for every split (alias == canonical if nothing was done).
    """
    mapping: Dict[str, str] = {}
    for canonical in SPLIT_ALIASES:
        alias = _find_alias(dataset_dir, canonical)
        if alias is None:
            raise FileNotFoundError(
                f"{dataset_dir}: no folder for split '{canonical}' "
                f"(looked for {SPLIT_ALIASES[canonical]}); found {sorted(os.listdir(dataset_dir))}"
            )
        if alias != canonical:
            os.symlink(alias, os.path.join(dataset_dir, canonical))
        mapping[canonical] = alias
    return mapping


def materialize_dataset(src_dir: str, dst_dir: str) -> List[str]:
    """Copy the four canonical splits (following symlinks) and any other plain files of
    ``src_dir`` to ``dst_dir``. Alias folders are not copied twice. Returns copied names."""
    os.makedirs(dst_dir, exist_ok=True)
    aliases = {a for names in SPLIT_ALIASES.values() for a in names}
    copied: List[str] = []
    for canonical in SPLIT_ALIASES:
        shutil.copytree(os.path.join(src_dir, canonical), os.path.join(dst_dir, canonical),
                        symlinks=False, dirs_exist_ok=True)
        copied.append(canonical)
    for entry in sorted(os.listdir(src_dir)):
        path = os.path.join(src_dir, entry)
        if entry in aliases or os.path.isdir(path):
            continue
        shutil.copy2(path, os.path.join(dst_dir, entry))
        copied.append(entry)
    return copied


def headline_counts(counts: Dict) -> Dict[str, float]:
    """Users / items / interactions / mean length from ``src.pilot.data.dataset_counts``.

    Users and interactions come from ``testing`` (full sequences). Items is the size of the
    semantic-ID table if present, else the number of distinct items seen in ``testing``.
    """
    testing = counts.get("testing") or {}
    users = int(testing.get("rows", 0))
    interactions = int(testing.get("interactions", 0))
    items = counts.get("num_items_in_sid_table") or testing.get("unique_items", 0)
    return {
        "users": users,
        "items": int(items),
        "interactions": interactions,
        "avg_length": interactions / users if users else float("nan"),
        "items_source": "sid_table" if counts.get("num_items_in_sid_table") else "testing_unique_items",
    }


def compare_counts(headline: Dict, expected: Dict[str, int] = EXPECTED_COUNTS) -> List[str]:
    """One warning string per count that differs from the expected value."""
    return [
        f"{key}: got {headline.get(key)}, expected {value}"
        for key, value in expected.items()
        if int(headline.get(key, -1)) != int(value)
    ]


def manifest_summary(manifest: Dict) -> Dict:
    keys = ("method", "attack_type", "target_strategy", "placement", "target_items",
            "poisoning_ratio", "n_target_items", "p_two_targets", "n_clean_users",
            "n_spam_users", "max_clean_user_id", "first_spam_user_id", "last_spam_user_id",
            "seed", "target_clicks_mean", "target_clicks_min", "target_clicks_max")
    return {k: manifest.get(k) for k in keys}


# ---- smoke projection -----------------------------------------------------------------
def project_runtime(
    steps_per_sec: float,
    validation_seconds: float,
    val_every_steps: int,
    targets: Iterable[int] = (5000, 10000, 20000),
    snapshot_counts: Iterable[int] = (20, 30, 40),
    session_hours: float = 8.25,
) -> List[Dict]:
    """Projected wall-clock for ``N`` optimizer steps: training at the measured rate plus one
    validation every ``val_every_steps`` steps; with K = round(N / n) for n snapshots and the
    number of Kaggle sessions of ``session_hours`` usable hours each."""
    rows = []
    for n_steps in targets:
        train_h = n_steps / steps_per_sec / 3600.0
        n_val = n_steps // val_every_steps
        val_h = n_val * validation_seconds / 3600.0
        rows.append({
            "optimizer_steps": int(n_steps),
            "train_hours": train_h,
            "validations": int(n_val),
            "validation_hours": val_h,
            "total_hours": train_h + val_h,
            "session_hours": float(session_hours),
            "kaggle_sessions": math.ceil((train_h + val_h) / session_hours),
            "K_for_snapshots": {int(n): max(1, int(round(n_steps / n))) for n in snapshot_counts},
        })
    return rows


# ---- checkpoints / resume -------------------------------------------------------------
def read_global_step(ckpt_path: str) -> int:
    import torch

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    return int(ckpt.get("global_step", -1))


def find_resume_run_dir(
    input_root: str, run_name: str, step_reader: Callable[[str], int] = read_global_step
) -> Optional[str]:
    """Among attached inputs, the ``.../run/<run_name>`` directory whose ``last.ckpt`` has the
    highest ``global_step``; None if there is none."""
    pattern = os.path.join(input_root, "**", "run", run_name, "checkpoints", "last.ckpt")
    best: Optional[Tuple[int, str]] = None
    for ckpt in glob.glob(pattern, recursive=True):
        step = step_reader(ckpt)
        if best is None or step > best[0]:
            best = (step, os.path.dirname(os.path.dirname(ckpt)))
    return None if best is None else best[1]


def best_checkpoint(run_dir: str, run_meta: Optional[Dict] = None) -> str:
    """Best checkpoint of a run: ``best_model_path`` from run_meta.json if it exists, else
    the single non-``last`` checkpoint in ``<run_dir>/checkpoints``."""
    if run_meta and run_meta.get("best_model_path") and os.path.isfile(run_meta["best_model_path"]):
        return run_meta["best_model_path"]
    ckpts = sorted(
        p for p in glob.glob(os.path.join(run_dir, "checkpoints", "*.ckpt"))
        if not os.path.basename(p).startswith("last")
    )
    if len(ckpts) != 1:
        raise FileNotFoundError(f"expected one best checkpoint in {run_dir}/checkpoints, got {ckpts}")
    return ckpts[0]


# ---- metrics --------------------------------------------------------------------------
def gate_check(metrics: Dict[str, float], recall_min: float = GATE_RECALL_AT_10,
               ndcg_min: float = GATE_NDCG_AT_10) -> Tuple[bool, Dict]:
    recall = metrics.get("test/recall@10")
    ndcg = metrics.get("test/ndcg@10")
    if recall is None or ndcg is None:
        raise KeyError("metrics need test/recall@10 and test/ndcg@10")
    ok = recall >= recall_min and ndcg >= ndcg_min
    return ok, {"recall@10": recall, "recall_min": recall_min, "ndcg@10": ndcg,
                "ndcg_min": ndcg_min, "pass": ok}


def spam_metrics(metrics: Dict[str, float]) -> Dict[str, float]:
    """SH@k / ASI@k entries of a test-metrics dict."""
    return {k: v for k, v in metrics.items() if k.split("/")[-1].split("@")[0] in ("SH", "ASI")}


_BIG = {
    "P": ["#### ", "#   #", "#### ", "#    ", "#    "],
    "A": [" ### ", "#   #", "#####", "#   #", "#   #"],
    "S": [" ####", "#    ", " ### ", "    #", "#### "],
    "F": ["#####", "#    ", "#### ", "#    ", "#    "],
    "I": ["#####", "  #  ", "  #  ", "  #  ", "#####"],
    "L": ["#    ", "#    ", "#    ", "#    ", "#####"],
}


def big_text(word: str) -> str:
    """Block letters for PASS / FAIL."""
    return "\n".join("  ".join(_BIG[c][row] for c in word.upper()) for row in range(5))


# ---- subprocess with a time budget ----------------------------------------------------
def _is_progress_line(line: str) -> bool:
    return ("it/s" in line or "s/it" in line) and ("%" in line or "|" in line)


def run_with_budget(
    cmd: Sequence[str],
    budget_seconds: Optional[float],
    log_path: str,
    cwd: Optional[str] = None,
    env: Optional[Dict[str, str]] = None,
    grace_seconds: float = 300.0,
    echo: bool = True,
) -> Dict:
    """Run ``cmd``, tee its output to ``log_path`` (progress-bar lines only go to the log),
    and stop it once ``budget_seconds`` have passed: SIGINT to the process group, then
    SIGKILL after ``grace_seconds``. Returns ``{returncode, budget_hit, seconds}``."""
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    start = time.time()
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"\n$ {' '.join(cmd)}\n")
        log.flush()
        proc = subprocess.Popen(
            list(cmd), cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, start_new_session=True,
        )

        def pump() -> None:
            assert proc.stdout is not None
            for line in proc.stdout:
                log.write(line)
                log.flush()
                if echo and not _is_progress_line(line):
                    print(line, end="", flush=True)

        reader = threading.Thread(target=pump, daemon=True)
        reader.start()
        budget_hit = False
        while proc.poll() is None:
            if budget_seconds is not None and time.time() - start > budget_seconds:
                budget_hit = True
                print(f"\n[budget] {budget_seconds / 3600:.2f} h reached: sending SIGINT", flush=True)
                try:
                    os.killpg(proc.pid, signal.SIGINT)
                    proc.wait(timeout=grace_seconds)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                break
            time.sleep(1.0)
        proc.wait()
        reader.join(timeout=30)
    return {"returncode": proc.returncode, "budget_hit": budget_hit,
            "seconds": time.time() - start}


def read_json(path: str) -> Dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def update_gpu_ledger(path: str, session_key: str, label: str, hours: float) -> float:
    """Record ``hours`` of GPU-session time for ``session_key`` in a JSON ledger and return the
    total over all recorded sessions (the ledger travels with the outputs across resumes)."""
    ledger: Dict = read_json(path) if os.path.isfile(path) else {"sessions": {}}
    ledger["sessions"][session_key] = {"hours": float(hours), "last_label": label,
                                       "updated": time.strftime("%Y-%m-%dT%H:%M:%S")}
    total = sum(s["hours"] for s in ledger["sessions"].values())
    ledger["total_hours"] = total
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(ledger, f, indent=2)
    os.replace(tmp, path)
    return total
