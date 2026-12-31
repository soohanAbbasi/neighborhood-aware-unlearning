"""Speed audit tools (measurement only; nothing here changes how a run trains).

``StepProfiler`` is a Lightning callback added only by explicit Hydra flags (``+callbacks...``,
absent from every repo config). Per training micro-batch it records
- host time: from the end of the previous micro-batch to the start of this one (waiting for
  the dataloader, i.e. reading + preprocessing + collate if the workers fall behind, plus the
  host-to-device copy);
- device time: training_step + backward (+ the optimizer step on the last micro-batch of an
  accumulation window), bracketed by ``torch.cuda.synchronize``;
- the number of windows in the micro-batch and its peak GPU memory.
Optionally it runs one forward + backward on a worst-case micro-batch (the longest windows of
the first micro-batch, tiled to ``worst_case_windows`` rows) to measure the memory headroom;
gradients of that pass are discarded before training continues.

``profile_variants`` lists the short throwaway runs of 01_train ``MODE = "profile"``;
``profile_summary`` turns their reports into speedups and projected hours.
"""
from __future__ import annotations

import json
import os
import statistics
import time
from dataclasses import replace
from typing import Dict, List, Optional, Sequence

import lightning as L
import torch


def summarize(xs: Sequence[float]) -> Dict[str, Optional[float]]:
    """n, mean, median, p90, max and total of a list of numbers (None fields when empty)."""
    xs = sorted(float(x) for x in xs)
    if not xs:
        return {"n": 0, "mean": None, "median": None, "p90": None, "max": None, "total": 0.0}
    return {"n": len(xs), "mean": statistics.fmean(xs), "median": statistics.median(xs),
            "p90": xs[min(len(xs) - 1, int(0.9 * len(xs)))], "max": xs[-1], "total": sum(xs)}


def tile_to_windows(model_input, label_data, n_windows: int):
    """A worst-case micro-batch: the rows of ``model_input`` ordered longest first (by mask
    sum), repeated cyclically to ``n_windows`` rows; labels and label locations follow their
    rows (labels are flat, ``n_labels_per_row`` per row, as built by NextKTokenMasking)."""
    n = model_input.mask.shape[0]
    order = torch.argsort(model_input.mask.sum(1), descending=True, stable=True)
    idx = order.repeat((n_windows + n - 1) // n)[:n_windows]
    seqs = {k: v[idx] for k, v in model_input.transformed_sequences.items()}
    labels, locations = {}, {}
    for k, v in label_data.labels.items():
        per_row = v.numel() // n
        labels[k] = v.reshape(n, per_row)[idx].reshape(-1)
        if k in label_data.label_location:
            loc = label_data.label_location[k].reshape(n, per_row, -1)[idx].clone()
            loc[:, :, 0] = torch.arange(n_windows, device=loc.device).unsqueeze(1)
            locations[k] = loc.reshape(n_windows * per_row, -1)
    user_ids = model_input.user_id_list
    if isinstance(user_ids, torch.Tensor):
        user_ids = user_ids[idx]
    return (replace(model_input, transformed_sequences=seqs, mask=model_input.mask[idx],
                    user_id_list=user_ids),
            replace(label_data, labels=labels, label_location=locations))


def _unwrap_input(batch):
    """The SequentialModelInputData inside a (possibly nested) training batch tuple."""
    x = batch
    while not hasattr(x, "transformed_sequences"):
        x = x[0]
    return x


def _unwrap_pair(batch):
    """(model_input, label_data) of a training batch."""
    x = batch
    while not hasattr(x[0], "transformed_sequences"):
        x = x[0]
    return x[0], x[1]


class StepProfiler(L.Callback):
    """Per micro-batch host and device time (see module docstring). Writes ``out_path`` (rank 0)
    or ``out_path`` with ``.rank<r>`` before the extension (other ranks) at the end of fit.

    Micro-batches before optimizer step ``warmup_steps`` are recorded but excluded from the
    summary (worker start-up, CUDA kernel selection, allocator growth)."""

    def __init__(self, out_path: str, warmup_steps: int = 2,
                 worst_case_windows: Optional[int] = None):
        self.out_path, self.warmup_steps = out_path, int(warmup_steps)
        self.worst_case_windows = worst_case_windows
        self.rows: List[Dict] = []
        self.worst_case: Optional[Dict] = None
        self.t_prev_end: Optional[float] = None
        self.t_start: Optional[float] = None
        self.step_at_start = 0
        self.t_fit_start = None

    @staticmethod
    def _sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def on_train_start(self, trainer, pl_module) -> None:
        self._sync()
        self.t_fit_start = self.t_prev_end = time.perf_counter()

    def _run_worst_case(self, trainer, pl_module, batch) -> None:
        model_input, label_data = tile_to_windows(*_unwrap_pair(batch), self.worst_case_windows)
        gpu = torch.cuda.is_available()
        if gpu:
            torch.cuda.reset_peak_memory_stats()
        result = {"windows": int(model_input.mask.shape[0]),
                  "tokens_per_window_max": int(model_input.mask.sum(1).max())}
        try:
            with trainer.precision_plugin.forward_context():
                _, loss = pl_module.model_step(model_input=model_input, label_data=label_data)
            loss.backward()
            self._sync()
            result["ok"] = True
        except torch.cuda.OutOfMemoryError as e:  # report, do not crash the profile run
            result.update({"ok": False, "error": str(e).splitlines()[0]})
        finally:
            pl_module.zero_grad(set_to_none=True)
        if gpu:
            result["peak_gpu_mem_allocated_gb"] = torch.cuda.max_memory_allocated() / 1e9
            result["peak_gpu_mem_reserved_gb"] = torch.cuda.max_memory_reserved() / 1e9
            torch.cuda.empty_cache()
        self.worst_case = result
        print(f"[profile] worst-case micro-batch: {result}", flush=True)

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx) -> None:
        if self.worst_case_windows and self.worst_case is None:
            if trainer.world_size > 1:
                # A pass outside the DDP wrapper would fire DDP's gradient hooks; the per-GPU
                # micro-batch is the same as on one device, so the single-device check covers it.
                self.worst_case = {"skipped": "world_size > 1"}
            else:
                self._run_worst_case(trainer, pl_module, batch)
            self._sync()
            self.t_prev_end = time.perf_counter()  # the extra pass is not data wait
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self._sync()
        self.t_start = time.perf_counter()
        self.step_at_start = int(trainer.global_step)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        self._sync()
        now = time.perf_counter()
        x = _unwrap_input(batch)
        gpu = torch.cuda.is_available()
        self.rows.append({
            "step_before": self.step_at_start, "step_after": int(trainer.global_step),
            "host_s": self.t_start - self.t_prev_end, "device_s": now - self.t_start,
            "windows": int(x.mask.shape[0]), "real_tokens": int(x.mask.sum()),
            "peak_gpu_mem_allocated_gb": torch.cuda.max_memory_allocated() / 1e9 if gpu else None,
        })
        self.t_prev_end = now

    def report(self, trainer) -> Dict:
        return build_report(self.rows, self.warmup_steps, self.worst_case, {
            "world_size": trainer.world_size, "global_rank": trainer.global_rank,
            "accumulate_grad_batches": trainer.accumulate_grad_batches,
            "precision": str(trainer.precision),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "cpu_count": os.cpu_count(),
            "peak_gpu_mem_reserved_gb_run": (torch.cuda.max_memory_reserved() / 1e9
                                             if torch.cuda.is_available() else None)})

    def on_train_end(self, trainer, pl_module) -> None:
        path = self.out_path
        if trainer.global_rank != 0:
            root, ext = os.path.splitext(path)
            path = f"{root}.rank{trainer.global_rank}{ext}"
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.report(trainer), f, indent=1)


def build_report(rows: Sequence[Dict], warmup_steps: int, worst_case: Optional[Dict],
                 meta: Dict) -> Dict:
    """Summary of StepProfiler rows: micro-batches that started at or after optimizer step
    ``warmup_steps`` count; seconds per optimizer step = (host + device) per optimizer step
    over the complete steps measured."""
    steady = [r for r in rows if r["step_before"] >= warmup_steps]
    steps = sorted({r["step_after"] for r in steady if r["step_after"] > r["step_before"]})
    host = [r["host_s"] for r in steady]
    device = [r["device_s"] for r in steady]
    total = sum(host) + sum(device)
    mem = [r["peak_gpu_mem_allocated_gb"] for r in steady if r["peak_gpu_mem_allocated_gb"] is not None]
    return {**meta, "warmup_steps": warmup_steps, "micro_batches_measured": len(steady),
            "opt_steps_measured": len(steps),
            "host_s_per_micro_batch": summarize(host), "device_s_per_micro_batch": summarize(device),
            "host_share": (sum(host) / total) if total else None,
            "s_per_opt_step": (total / len(steps)) if steps else None,
            "windows_per_micro_batch": summarize([r["windows"] for r in steady]),
            "peak_gpu_mem_allocated_gb": max(mem) if mem else None,
            "worst_case": worst_case, "rows": list(rows)}


# ---------------------------------------------------------------------------
# Profile variants for 01_train MODE = "profile" (throwaway runs, nothing is kept)
# ---------------------------------------------------------------------------

NO_VALIDATION = ["++trainer.limit_val_batches=0", "callbacks.model_checkpoint=null",
                 "callbacks.early_stopping=null"]
DDP2 = ["trainer.devices=2", "trainer.strategy=ddp", "trainer.accumulate_grad_batches=8",
        "trainer.val_check_interval=800"]


def profile_variants(n_gpus: int) -> Dict[str, List[str]]:
    """Hydra overrides per variant (on top of the repo config, one device). Every variant keeps
    the model, 32 users per micro-batch, max_batch_size 512 and 512 users per optimizer step."""
    v = {
        "fp32_workers1": [],  # repo config (num_workers 1)
        "fp32_workers0": ["data_loading.train_dataloader_config.dataloader.num_workers=0",
                          "data_loading.train_dataloader_config.dataloader.timeout=0"],
        "fp32_workers2": ["data_loading.train_dataloader_config.dataloader.num_workers=2"],
        "amp16_workers1": ["trainer.precision=16-mixed"],
    }
    if n_gpus >= 2:
        v["ddp2_fp32_workers1"] = list(DDP2)
        v["ddp2_amp16_workers1"] = DDP2 + ["trainer.precision=16-mixed"]
    return v


def _key(override: str) -> str:
    return override.split("=", 1)[0].lstrip("+")


def merge_overrides(base: Sequence[str], extra: Sequence[str]) -> List[str]:
    """``base`` then ``extra``; for a key set more than once only the last value is kept, in
    the position of that last value (Hydra does not accept two values for one key). Keys
    compare without a leading ``+``/``++``."""
    merged = list(base) + list(extra)
    last = {_key(o): i for i, o in enumerate(merged)}
    return [o for i, o in enumerate(merged) if last[_key(o)] == i]


def conflicting_keys(train_extra: Sequence[str], variant_flags: Sequence[str]) -> List[str]:
    """Keys that both TRAIN_EXTRA and a profile variant set (the variant would silently lose
    its setting, e.g. the OOM rule's accumulation under DDP), sorted."""
    return sorted({_key(o) for o in train_extra} & {_key(o) for o in variant_flags})


def profiler_overrides(out_path: str, warmup_steps: int = 2,
                       worst_case_windows: Optional[int] = 512) -> List[str]:
    """Hydra flags that add StepProfiler."""
    p = "+callbacks.pilot_profiler"
    flags = [f"{p}._target_=src.pilot.profiling.StepProfiler", f"{p}.out_path='{out_path}'",
             f"{p}.warmup_steps={int(warmup_steps)}"]
    if worst_case_windows:
        flags.append(f"{p}.worst_case_windows={int(worst_case_windows)}")
    return flags


def profile_summary(reports: Dict[str, Dict], val_s: Optional[float],
                    baseline: str = "fp32_workers1",
                    horizons: Sequence[int] = (5000, 10000, 20000)) -> Dict[str, Dict]:
    """Per variant: seconds per optimizer step, speedup vs ``baseline`` and projected hours
    for ``horizons`` optimizer steps, with one validation per 100 optimizer steps costing
    ``val_s`` seconds (the smoke run's measured value; validation is not profiled here, so it
    is scaled by nothing: DDP and AMP projections keep the single-device fp32 validation time
    and are therefore conservative)."""
    base = (reports.get(baseline) or {}).get("s_per_opt_step")
    out = {}
    for name, r in reports.items():
        s = r.get("s_per_opt_step")
        row = {"s_per_opt_step": s, "speedup_vs_baseline": (base / s) if (base and s) else None,
               "host_share": r.get("host_share"),
               "host_s_per_micro_batch": (r.get("host_s_per_micro_batch") or {}).get("mean"),
               "device_s_per_micro_batch": (r.get("device_s_per_micro_batch") or {}).get("mean"),
               "peak_gpu_mem_allocated_gb": r.get("peak_gpu_mem_allocated_gb"),
               "worst_case": r.get("worst_case"), "hours": {}}
        if s:
            for h in horizons:
                row["hours"][h] = (h * s + (h // 100) * (val_s or 0.0)) / 3600
        out[name] = row
    return out
