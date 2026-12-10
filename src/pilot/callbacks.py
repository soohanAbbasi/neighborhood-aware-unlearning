"""Opt-in Lightning callbacks for the pilot (enabled only through Hydra flags).

* ``PilotSnapshotCheckpoint``: weights-only snapshots every K optimizer steps, kept forever.
* ``PilotRunMetaCallback``: writes ``run_meta.json`` during/after training and the test
  metrics file after ``trainer.test``.

Neither callback touches the model, the loss, the optimizer, or the data.
"""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import torch
from lightning import Callback, LightningModule, Trainer
from lightning.pytorch.callbacks import ModelCheckpoint

from src.pilot.run_info import environment_info, git_info, write_json

SNAPSHOT_FILENAME = "snapshot_step{step:07d}"


class PilotSnapshotCheckpoint(ModelCheckpoint):
    """``ModelCheckpoint`` preset: weights-only, every ``every_n_train_steps`` optimizer
    steps, ``save_top_k=-1`` (keep all), no monitor, no ``last.ckpt``.

    ``dirpath`` must differ from every other ``ModelCheckpoint``'s directory, so the repo's
    resume logic (which picks the newest ``*.ckpt`` in ``callbacks.model_checkpoint.dirpath``)
    can never pick a weights-only snapshot.
    """

    def __init__(self, dirpath: str, every_n_train_steps: int) -> None:
        if every_n_train_steps is None or int(every_n_train_steps) <= 0:
            raise ValueError("every_n_train_steps must be a positive integer")
        super().__init__(
            dirpath=dirpath,
            filename=SNAPSHOT_FILENAME,
            monitor=None,
            save_last=False,
            save_top_k=-1,
            save_weights_only=True,
            auto_insert_metric_name=False,
            every_n_train_steps=int(every_n_train_steps),
            save_on_train_epoch_end=False,
        )

    def setup(self, trainer: Trainer, pl_module: LightningModule, stage: str) -> None:
        super().setup(trainer, pl_module, stage)
        mine = os.path.realpath(str(self.dirpath))
        for cb in trainer.callbacks:
            if cb is self or not isinstance(cb, ModelCheckpoint) or cb.dirpath is None:
                continue
            if os.path.realpath(str(cb.dirpath)) == mine:
                raise ValueError(
                    f"PilotSnapshotCheckpoint dirpath {mine} is also used by another "
                    "ModelCheckpoint; use a separate directory (e.g. <run_dir>/snapshots)."
                )


def _cuda_root_device(trainer: Trainer) -> Optional[torch.device]:
    """The trainer's root device if it is a CUDA device, else None (e.g. a CPU run on a
    machine where CUDA is available)."""
    device = trainer.strategy.root_device
    return device if device.type == "cuda" else None


def _decoding_info(pl_module: LightningModule) -> Dict[str, Any]:
    return {
        "beam_width": getattr(pl_module, "top_k_for_generation", None),
        "constrained_decoding": getattr(pl_module, "should_check_prefix", None),
    }


def _to_python(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.item() if value.numel() == 1 else value.tolist()
    return value


class PilotRunMetaCallback(Callback):
    """Writes ``<out_dir>/<run_meta_filename>`` and ``<out_dir>/<metrics_filename>``.

    ``run_meta.json`` is (re)written at every validation end and at fit end. Training
    wall-clock, the number of training batches seen, and the peak GPU memory are stored in
    the callback state, so they continue across resumes from a full checkpoint
    (``last.ckpt``). Time after the last checkpoint of an interrupted session is lost.

    The metrics file is written at test end with all ``test/*`` metrics plus the decoding
    settings (beam width, constrained flag) of the evaluated model.
    """

    def __init__(
        self,
        out_dir: str,
        seed: Optional[int] = None,
        data_dir: Optional[str] = None,
        semantic_id_path: Optional[str] = None,
        batch_size_per_device: Optional[int] = None,
        metrics_filename: str = "metrics.json",
        run_meta_filename: str = "run_meta.json",
        compute_dataset_counts: bool = True,
    ) -> None:
        super().__init__()
        self.out_dir = str(out_dir)
        self.seed = seed
        self.data_dir = data_dir
        self.semantic_id_path = semantic_id_path
        self.batch_size_per_device = batch_size_per_device
        self.metrics_filename = metrics_filename
        self.run_meta_filename = run_meta_filename
        self.compute_dataset_counts = compute_dataset_counts
        # Checkpointed state.
        self.train_batches_seen = 0
        self.wall_clock_accumulated = 0.0
        # None until a fit segment has run on CUDA (CPU runs never report GPU memory).
        self.peak_gpu_memory_bytes: Optional[int] = None
        self.dataset_counts: Optional[Dict[str, Any]] = None
        self.resumes = 0
        # Per-process state.
        self._segment_start: Optional[float] = None
        self._cuda_device: Optional[torch.device] = None

    # ---- state -------------------------------------------------------------------------
    def _wall_clock(self) -> float:
        current = 0.0 if self._segment_start is None else time.time() - self._segment_start
        return self.wall_clock_accumulated + current

    def _peak_memory(self) -> Optional[int]:
        """Peak allocated GPU memory over all fit segments that ran on CUDA; None if none did."""
        if self._cuda_device is None:
            return self.peak_gpu_memory_bytes
        current = int(torch.cuda.max_memory_allocated(self._cuda_device))
        if self.peak_gpu_memory_bytes is None:
            return current
        return max(self.peak_gpu_memory_bytes, current)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "train_batches_seen": self.train_batches_seen,
            "wall_clock_seconds": self._wall_clock(),
            "peak_gpu_memory_bytes": self._peak_memory(),
            "dataset_counts": self.dataset_counts,
            "resumes": self.resumes,
        }

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        self.train_batches_seen = int(state_dict.get("train_batches_seen", 0))
        self.wall_clock_accumulated = float(state_dict.get("wall_clock_seconds", 0.0))
        peak = state_dict.get("peak_gpu_memory_bytes")
        self.peak_gpu_memory_bytes = None if peak is None else int(peak)
        self.dataset_counts = state_dict.get("dataset_counts")
        self.resumes = int(state_dict.get("resumes", 0)) + 1

    # ---- hooks -------------------------------------------------------------------------
    def on_fit_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self._segment_start = time.time()
        self._cuda_device = _cuda_root_device(trainer)
        if self.compute_dataset_counts and self.dataset_counts is None and self.data_dir:
            if trainer.is_global_zero:
                from src.pilot.data import dataset_counts

                self.dataset_counts = dataset_counts(self.data_dir, self.semantic_id_path)
                print(f"[pilot] dataset counts: {self.dataset_counts}")

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        self.train_batches_seen += 1

    def on_validation_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if trainer.state.fn == "fit":
            self._write_run_meta(trainer, pl_module)

    def on_fit_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self._write_run_meta(trainer, pl_module)

    def on_test_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if not trainer.is_global_zero:
            return
        metrics = {
            k: _to_python(v)
            for k, v in trainer.callback_metrics.items()
            if k.startswith("test/")
        }
        payload = {
            "metrics": metrics,
            "decoding": _decoding_info(pl_module),
            "ckpt_path": getattr(trainer, "ckpt_path", None),
            "seed": self.seed,
            "data_dir": self.data_dir,
            "semantic_id_path": self.semantic_id_path,
            "written_at": datetime.now(timezone.utc).isoformat(),
            **git_info(),
            **environment_info(),
        }
        write_json(os.path.join(self.out_dir, self.metrics_filename), payload)

    # ---- writer ------------------------------------------------------------------------
    def _write_run_meta(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if not trainer.is_global_zero or not self.run_meta_filename:
            return
        rows = (
            self.train_batches_seen * int(self.batch_size_per_device)
            if self.batch_size_per_device
            else None
        )
        train_rows = (
            (self.dataset_counts or {}).get("training") or {}
        ).get("rows")
        ckpt_cb = getattr(trainer, "checkpoint_callback", None)
        peak = self._peak_memory()
        payload = {
            "run_name": os.path.basename(os.path.normpath(self.out_dir)),
            "wall_clock_seconds": self._wall_clock(),
            "peak_gpu_memory_bytes": peak,
            "peak_gpu_memory_gib": None if peak is None else peak / 2**30,
            "optimizer_steps": int(trainer.global_step),
            "train_batches_seen": self.train_batches_seen,
            "accumulate_grad_batches": int(trainer.accumulate_grad_batches),
            "batch_size_per_device": self.batch_size_per_device,
            "rows_consumed": rows,
            # The training stream is infinite (Lightning stays in epoch 0), so epochs are
            # derived as rows consumed / training rows.
            "epochs_equivalent": (rows / train_rows) if rows and train_rows else None,
            "lightning_epoch": int(trainer.current_epoch),
            "precision": str(trainer.precision),
            "num_devices": int(trainer.num_devices),
            "resumes": self.resumes,
            "dataset_counts": self.dataset_counts,
            "decoding": _decoding_info(pl_module),
            "seed": self.seed,
            "data_dir": self.data_dir,
            "semantic_id_path": self.semantic_id_path,
            "best_model_path": getattr(ckpt_cb, "best_model_path", None),
            "best_model_score": _to_python(getattr(ckpt_cb, "best_model_score", None)),
            "updated_at": datetime.now(timezone.utc).isoformat(),
            **git_info(),
            **environment_info(),
        }
        write_json(os.path.join(self.out_dir, self.run_meta_filename), payload)


class PilotTimingCallback(Callback):
    """Wall-clock timing for the Kaggle smoke run (read-only; touches nothing else).

    Records the duration of every validation run during ``fit`` (the sanity check is
    recorded separately), the training time without validation, the optimizer step count
    and the peak GPU memory. Writes ``out_path`` (JSON) after every validation and at fit end.
    """

    def __init__(self, out_path: str) -> None:
        self.out_path = out_path
        self.fit_start: Optional[float] = None
        self.fit_seconds: float = 0.0
        self.start_step: int = 0
        self.validation_seconds: list = []
        self.validation_steps: list = []
        self.sanity_check_seconds: Optional[float] = None
        self._val_start: Optional[float] = None
        self._cuda_device: Optional[torch.device] = None

    def on_fit_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self.fit_start = time.time()
        self.start_step = int(trainer.global_step)
        self._cuda_device = _cuda_root_device(trainer)
        if self._cuda_device is not None:
            torch.cuda.reset_peak_memory_stats(self._cuda_device)

    def on_validation_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self._val_start = time.time()

    def on_validation_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if self._val_start is None or trainer.state.fn != "fit":
            return
        duration = time.time() - self._val_start
        self._val_start = None
        if trainer.sanity_checking:
            self.sanity_check_seconds = duration
        else:
            self.validation_seconds.append(duration)
            self.validation_steps.append(int(trainer.global_step))
        self._write(trainer)

    def on_fit_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self._write(trainer)

    def summary(self, global_step: int) -> Dict[str, Any]:
        """Timing summary; ``train_seconds`` excludes validation and the sanity check.
        GPU memory is reported only when the trainer runs on CUDA, otherwise None."""
        fit_seconds = time.time() - self.fit_start if self.fit_start is not None else 0.0
        val_total = float(sum(self.validation_seconds))
        train_seconds = fit_seconds - val_total - float(self.sanity_check_seconds or 0.0)
        steps = int(global_step) - self.start_step
        peak_alloc = peak_reserved = None
        if self._cuda_device is not None:
            peak_alloc = int(torch.cuda.max_memory_allocated(self._cuda_device))
            peak_reserved = int(torch.cuda.max_memory_reserved(self._cuda_device))
        return {
            "optimizer_steps": steps,
            "global_step": int(global_step),
            "fit_seconds": fit_seconds,
            "train_seconds_without_validation": train_seconds,
            "optimizer_steps_per_sec": steps / train_seconds if train_seconds > 0 else None,
            "sanity_check_seconds": self.sanity_check_seconds,
            "validation_seconds": list(self.validation_seconds),
            "validation_at_steps": list(self.validation_steps),
            "mean_validation_seconds": (
                val_total / len(self.validation_seconds) if self.validation_seconds else None
            ),
            "peak_gpu_memory_allocated_bytes": peak_alloc,
            "peak_gpu_memory_reserved_bytes": peak_reserved,
        }

    def _write(self, trainer: Trainer) -> None:
        if trainer.is_global_zero:
            write_json(self.out_path, self.summary(trainer.global_step))


def batch_num_items(batch: Any) -> int:
    """Number of items in a predict batch: ``ItemData.item_ids``, a tensor, a dict of
    tensors/lists, a collated list of batched tensors, or a plain list.
    Returns 0 if it cannot be determined."""
    item_ids = getattr(batch, "item_ids", None)
    if item_ids is not None:
        return len(item_ids)
    if isinstance(batch, torch.Tensor):
        return int(batch.shape[0]) if batch.dim() > 0 else 1
    if isinstance(batch, dict):
        for value in batch.values():
            n = batch_num_items(value)
            if n:
                return n
        return 0
    if isinstance(batch, (list, tuple)):
        # A collated list such as [features, labels] holds batched tensors.
        if batch and isinstance(batch[0], torch.Tensor) and batch[0].dim() > 0:
            return int(batch[0].shape[0])
        return len(batch)
    return 0


def format_progress(items: int, seconds: float, total: Optional[int] = None) -> str:
    """``[progress] 512 items (4.2%) in 3.0 min, 170.7 items/min, ETA 68.0 min``."""
    rate = items / (seconds / 60.0) if seconds > 0 else 0.0
    msg = f"[progress] {items} items"
    if total:
        msg += f" ({100.0 * items / total:.1f}%)"
    msg += f" in {seconds / 60.0:.1f} min, {rate:.1f} items/min"
    if total and rate > 0:
        msg += f", ETA {max(total - items, 0) / rate:.1f} min"
    return msg


class PilotPredictProgressCallback(Callback):
    """Prints items processed and items/min during ``trainer.predict`` (read-only).

    Enabled only through a Hydra flag, e.g.
    ``+callbacks.pilot_progress._target_=src.pilot.callbacks.PilotPredictProgressCallback``.
    A line is printed every ``every_n_batches`` batches and at the end.
    """

    def __init__(self, every_n_batches: int = 50, total_items: Optional[int] = None) -> None:
        self.every_n_batches = max(int(every_n_batches), 1)
        self.total_items = int(total_items) if total_items else None
        self.items = 0
        self.batches = 0
        self.start: Optional[float] = None

    def on_predict_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self.items, self.batches, self.start = 0, 0, time.time()
        print(f"[progress] predict started (total items: {self.total_items or 'unknown'})", flush=True)

    def on_predict_batch_end(self, trainer: Trainer, pl_module: LightningModule, outputs: Any,
                             batch: Any, batch_idx: int, dataloader_idx: int = 0) -> None:
        self.items += batch_num_items(batch)
        self.batches += 1
        if self.batches % self.every_n_batches == 0:
            print(format_progress(self.items, time.time() - (self.start or time.time()),
                                  self.total_items), flush=True)

    def on_predict_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        print(format_progress(self.items, time.time() - (self.start or time.time()),
                              self.total_items) + " (done)", flush=True)
