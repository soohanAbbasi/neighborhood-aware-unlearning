"""Lightning callbacks for the pilot. None is in any repo config: each is added only with an
explicit Hydra flag, e.g. ``+callbacks.pilot_progress._target_=src.pilot.callbacks.PredictProgress``.
"""

from __future__ import annotations

import time
from typing import Any, Optional

from lightning.pytorch.callbacks import Callback


def batch_size_of(batch: Any) -> int:
    """Number of items in a prediction batch (ItemData, tensor, dict of tensors or list)."""
    item_ids = getattr(batch, "item_ids", None)
    if item_ids is not None:
        return len(item_ids)
    if hasattr(batch, "shape"):
        return int(batch.shape[0])
    if isinstance(batch, dict):
        return batch_size_of(next(iter(batch.values()))) if batch else 0
    if isinstance(batch, (list, tuple)):
        if batch and hasattr(batch[0], "shape") and len(batch[0].shape) > 0:
            return int(batch[0].shape[0])  # e.g. a TensorDataset batch [x, y]
        return len(batch)
    return 1


def format_progress(done: int, total: Optional[int], seconds: float) -> str:
    """``[progress] 800 / 12101 items (6.6%) in 4.0 min | 200.0 items/min | ETA 56.5 min``."""
    minutes = seconds / 60.0
    rate = done / minutes if minutes > 0 else 0.0
    if total:
        eta = (total - done) / rate if rate > 0 else float("inf")
        return (f"[progress] {done} / {total} items ({100.0 * done / total:.1f}%) in {minutes:.1f} min"
                f" | {rate:.1f} items/min | ETA {eta:.1f} min")
    return f"[progress] {done} items in {minutes:.1f} min | {rate:.1f} items/min"


class PredictProgress(Callback):
    """Print items done, items/min and ETA during ``trainer.predict``.

    Prints every ``every_n_batches`` batches or at least every ``every_s`` seconds, and once
    at the end. Only reads the batch size; predictions are not touched.
    """

    def __init__(self, every_n_batches: int = 50, every_s: float = 60.0,
                 total_items: Optional[int] = None):
        self.every_n_batches = max(1, int(every_n_batches))
        self.every_s = float(every_s)
        self.total_items = total_items
        self.done = 0
        self.batches = 0
        self.start = None
        self.last_print = None

    def on_predict_start(self, trainer, pl_module) -> None:
        self.done = self.batches = 0
        self.start = self.last_print = time.time()
        print(f"[progress] predict started (total items: {self.total_items})", flush=True)

    def on_predict_batch_end(self, trainer, pl_module, outputs, batch, batch_idx,
                             dataloader_idx: int = 0) -> None:
        self.done += batch_size_of(batch)
        self.batches += 1
        now = time.time()
        if self.batches % self.every_n_batches == 0 or now - self.last_print >= self.every_s:
            print(format_progress(self.done, self.total_items, now - self.start), flush=True)
            self.last_print = now

    def on_predict_end(self, trainer, pl_module) -> None:
        print(format_progress(self.done, self.total_items, time.time() - self.start) + " (done)",
              flush=True)


# ---------------------------------------------------------------------------
# Training: timing, peak GPU memory, and a clean stop before the session limit
# ---------------------------------------------------------------------------


def steady_rate(steps: int, seconds: float, val_seconds: float) -> Optional[float]:
    """Optimizer steps per second over a window, validation time excluded (None if empty)."""
    train_s = seconds - val_seconds
    return steps / train_s if steps > 0 and train_s > 0 else None


def deadline_reached(now: float, interval_s: float, deadline: Optional[float],
                     safety: float = 1.2) -> bool:
    """True if one more training+validation interval (times ``safety``) would end after
    ``deadline``."""
    return deadline is not None and now + safety * interval_s > deadline


class TrainTimer(Callback):
    """Training timer and session-limit guard (writes a JSON status file).

    - Optimizer steps/s after ``warmup_steps`` steps, validation time excluded.
    - Duration of every validation; interval between validation ends.
    - Peak GPU memory (allocated and reserved) if CUDA is used.
    - ``deadline_unix``: at the end of a validation (where ModelCheckpoint writes
      ``last.ckpt``), stop training if one more interval would end after the deadline.
      The stop is ``trainer.should_stop`` (as EarlyStopping does), so fit returns normally.
    - ``stop_reason`` at the end of fit: time_limit, max_steps, early_stopping or other.
    """

    def __init__(self, status_path: str, deadline_unix: Optional[float] = None,
                 warmup_steps: int = 10, safety: float = 1.2, print_every_s: float = 300.0):
        self.status_path = status_path
        self.deadline = float(deadline_unix) if deadline_unix is not None else None
        self.warmup_steps = int(warmup_steps)
        self.safety = float(safety)
        self.print_every_s = float(print_every_s)
        self.stopped_by_time = False
        self.val_seconds = []
        self.intervals = []
        self.t0 = self.t_last_mark = self.t_warm = self.t_last_step = self.val_start = None
        self.t_train_start = None
        self.start_step = self.last_step = self.warm_step = None
        self.val_s_at_warm = 0.0
        self.last_print = 0.0
        self.stop_reason = None

    # -- helpers -----------------------------------------------------------
    def _rate(self) -> Optional[float]:
        if self.t_warm is None or self.last_step is None:
            return None
        return steady_rate(self.last_step - self.warm_step, self.t_last_step - self.t_warm,
                           sum(self.val_seconds) - self.val_s_at_warm)

    def status(self, trainer) -> dict:
        import torch

        gpu = torch.cuda.is_available() and str(getattr(trainer.strategy, "root_device", "")).startswith("cuda")
        es = getattr(trainer, "early_stopping_callback", None)
        return {
            "global_step": int(trainer.global_step),
            "start_step": self.start_step,
            "max_steps": int(trainer.max_steps),
            "accumulate_grad_batches": int(trainer.accumulate_grad_batches),
            "val_check_interval": trainer.val_check_interval,
            "fit_wall_s": None if self.t0 is None else time.time() - self.t0,
            "opt_steps_per_s": self._rate(),
            "opt_steps_per_s_incl_warmup": None if self.t_train_start is None else steady_rate(
                self.last_step - self.start_step, self.t_last_step - self.t_train_start,
                sum(self.val_seconds)),
            "steady_window_steps": None if self.warm_step is None or self.last_step is None
            else self.last_step - self.warm_step,
            "val_count": len(self.val_seconds),
            "val_seconds": self.val_seconds,
            "interval_seconds": self.intervals,
            "peak_gpu_mem_allocated_gb": torch.cuda.max_memory_allocated() / 1e9 if gpu else None,
            "peak_gpu_mem_reserved_gb": torch.cuda.max_memory_reserved() / 1e9 if gpu else None,
            "deadline_unix": self.deadline,
            "stopped_by_time": self.stopped_by_time,
            "stop_reason": self.stop_reason,
            "early_stopping": None if es is None else {
                "wait_count": int(es.wait_count), "patience": int(es.patience),
                "best_score": float(es.best_score) if es.best_score is not None else None},
        }

    def _write(self, trainer) -> None:
        import json
        import os

        if trainer.global_rank != 0:
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.status_path)), exist_ok=True)
        tmp = self.status_path + ".part"
        with open(tmp, "w") as f:
            json.dump(self.status(trainer), f, indent=1)
        os.replace(tmp, self.status_path)

    # -- hooks -------------------------------------------------------------
    def on_fit_start(self, trainer, pl_module) -> None:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self.t0 = self.t_last_mark = time.time()

    def on_train_start(self, trainer, pl_module) -> None:
        # After a resume the global step starts at the checkpoint's step.
        self.start_step = self.last_step = int(trainer.global_step)
        self.t_last_step = self.t_train_start = time.time()
        print(f"[timer] training starts at optimizer step {self.start_step}"
              + (f"; deadline in {(self.deadline - time.time()) / 3600:.2f} h" if self.deadline else ""),
              flush=True)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        step = int(trainer.global_step)
        if step == self.last_step:
            return  # still accumulating gradients
        now = time.time()
        self.last_step, self.t_last_step = step, now
        if self.t_warm is None and step - self.start_step >= self.warmup_steps:
            self.t_warm, self.warm_step, self.val_s_at_warm = now, step, sum(self.val_seconds)
        if now - self.last_print >= self.print_every_s:
            rate = self._rate()
            print(f"[timer] optimizer step {step} | {now - self.t0:.0f} s since fit start"
                  + (f" | {rate:.3f} steps/s (validation excluded)" if rate else ""), flush=True)
            self.last_print = now

    def on_validation_start(self, trainer, pl_module) -> None:
        if not trainer.sanity_checking:
            self.val_start = time.time()

    def on_validation_end(self, trainer, pl_module) -> None:
        if trainer.sanity_checking or self.val_start is None:
            return
        now = time.time()
        self.val_seconds.append(now - self.val_start)
        self.intervals.append(now - self.t_last_mark)
        self.t_last_mark = now
        print(f"[timer] validation {len(self.val_seconds)} at optimizer step {trainer.global_step}: "
              f"{self.val_seconds[-1]:.1f} s (interval {self.intervals[-1]:.1f} s)", flush=True)
        if deadline_reached(now, max(self.intervals), self.deadline, self.safety):
            trainer.should_stop = True
            self.stopped_by_time = True
            print(f"[timer] stopping before the session deadline at optimizer step "
                  f"{trainer.global_step} (last.ckpt is written at this validation)", flush=True)
        self._write(trainer)

    def on_train_end(self, trainer, pl_module) -> None:
        es = getattr(trainer, "early_stopping_callback", None)
        if self.stopped_by_time:
            self.stop_reason = "time_limit"
        elif trainer.max_steps not in (None, -1) and trainer.global_step >= trainer.max_steps:
            self.stop_reason = "max_steps"
        elif es is not None and es.wait_count >= es.patience:
            self.stop_reason = "early_stopping"
        else:
            self.stop_reason = "other"
        self._write(trainer)
        print(f"[timer] training ended: {self.stop_reason} at optimizer step {trainer.global_step}",
              flush=True)
