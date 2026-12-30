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
