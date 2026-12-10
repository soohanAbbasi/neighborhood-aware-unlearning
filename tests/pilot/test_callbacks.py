import glob
import json
import os

import pytest
import torch
from lightning import LightningModule, Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader, TensorDataset

from src.pilot.callbacks import PilotRunMetaCallback, PilotSnapshotCheckpoint


class TinyModule(LightningModule):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(2, 1)
        self.top_k_for_generation = 10
        self.should_check_prefix = False

    def training_step(self, batch, batch_idx):
        x, y = batch
        return ((self.lin(x) - y) ** 2).mean()

    def validation_step(self, batch, batch_idx):
        x, y = batch
        self.log("val/loss", ((self.lin(x) - y) ** 2).mean())

    def test_step(self, batch, batch_idx):
        self.log("test/recall@10", torch.tensor(0.5))
        self.log("test/ndcg@10", torch.tensor(0.25))

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.01)


def _loader():
    g = torch.Generator().manual_seed(0)
    return DataLoader(TensorDataset(torch.randn(400, 2, generator=g), torch.randn(400, 1, generator=g)),
                      batch_size=4)


def _trainer(tmp_path, max_steps, extra):
    main_ckpt = ModelCheckpoint(dirpath=str(tmp_path / "checkpoints"), save_last=True,
                                every_n_train_steps=2)
    return Trainer(
        accelerator="cpu", devices=1, max_steps=max_steps, accumulate_grad_batches=2,
        callbacks=[main_ckpt, *extra], logger=False, enable_progress_bar=False,
        enable_model_summary=False, val_check_interval=4, limit_val_batches=1,
        num_sanity_val_steps=0, default_root_dir=str(tmp_path),
    ), main_ckpt


def test_snapshots_every_k_steps_weights_only(tmp_path):
    snap = PilotSnapshotCheckpoint(dirpath=str(tmp_path / "snapshots"), every_n_train_steps=2)
    trainer, main_ckpt = _trainer(tmp_path, 6, [snap])
    trainer.fit(TinyModule(), _loader(), _loader())
    files = sorted(os.path.basename(p) for p in glob.glob(str(tmp_path / "snapshots" / "*.ckpt")))
    assert files == ["snapshot_step0000002.ckpt", "snapshot_step0000004.ckpt",
                     "snapshot_step0000006.ckpt"]
    ck = torch.load(tmp_path / "snapshots" / files[0], weights_only=False)
    assert ck["global_step"] == 2
    assert "optimizer_states" not in ck and "state_dict" in ck
    # the repo's checkpoint callback stays the primary one (used for best_model_path)
    assert trainer.checkpoint_callback is main_ckpt
    assert not any("snapshot" in p for p in os.listdir(tmp_path / "checkpoints"))


def test_snapshot_rejects_bad_config(tmp_path):
    with pytest.raises(ValueError):
        PilotSnapshotCheckpoint(dirpath=str(tmp_path), every_n_train_steps=0)
    snap = PilotSnapshotCheckpoint(dirpath=str(tmp_path / "checkpoints"), every_n_train_steps=2)
    trainer, _ = _trainer(tmp_path, 2, [snap])
    with pytest.raises(ValueError):
        trainer.fit(TinyModule(), _loader(), _loader())


def test_run_meta_and_metrics_and_resume(tmp_path):
    out = tmp_path / "pilot" / "run_x"
    meta_cb = PilotRunMetaCallback(out_dir=str(out), seed=2, batch_size_per_device=4,
                                   compute_dataset_counts=False)
    trainer, _ = _trainer(tmp_path, 6, [meta_cb])
    model = TinyModule()
    trainer.fit(model, _loader(), _loader())
    meta = json.load(open(out / "run_meta.json"))
    assert meta["optimizer_steps"] == 6 and meta["train_batches_seen"] == 12
    assert meta["rows_consumed"] == 48 and meta["seed"] == 2
    assert meta["decoding"] == {"beam_width": 10, "constrained_decoding": False}
    assert meta["run_name"] == "run_x" and meta["wall_clock_seconds"] >= 0
    assert "git_commit" in meta and "torch_version" in meta and meta["resumes"] == 0

    trainer.test(model, _loader())
    metrics = json.load(open(out / "metrics.json"))
    assert metrics["metrics"] == {"test/recall@10": 0.5, "test/ndcg@10": 0.25}
    assert metrics["decoding"]["beam_width"] == 10

    # resume from the full checkpoint: counters continue
    meta_cb2 = PilotRunMetaCallback(out_dir=str(out), seed=2, batch_size_per_device=4,
                                    compute_dataset_counts=False)
    trainer2, _ = _trainer(tmp_path, 8, [meta_cb2])
    trainer2.fit(TinyModule(), _loader(), _loader(),
                 ckpt_path=str(tmp_path / "checkpoints" / "last.ckpt"))
    meta2 = json.load(open(out / "run_meta.json"))
    assert meta2["optimizer_steps"] == 8 and meta2["train_batches_seen"] == 16
    assert meta2["resumes"] == 1
    assert meta2["wall_clock_seconds"] > 0


def test_secondary_metrics_filename(tmp_path):
    out = tmp_path / "pilot" / "run_y"
    model = TinyModule()
    model.top_k_for_generation, model.should_check_prefix = 20, True
    cb = PilotRunMetaCallback(out_dir=str(out), metrics_filename="metrics_beam20_constrained.json",
                              compute_dataset_counts=False)
    Trainer(accelerator="cpu", devices=1, callbacks=[cb], logger=False,
            enable_progress_bar=False).test(model, _loader())
    payload = json.load(open(out / "metrics_beam20_constrained.json"))
    assert payload["decoding"] == {"beam_width": 20, "constrained_decoding": True}
    assert not (out / "run_meta.json").exists()  # test-only runs never write run_meta


def _timing_fit(tmp_path):
    from src.pilot.callbacks import PilotTimingCallback

    out = tmp_path / "timing.json"
    timing = PilotTimingCallback(out_path=str(out))
    trainer = Trainer(
        accelerator="cpu", devices=1, max_steps=6, accumulate_grad_batches=2,
        callbacks=[timing], logger=False, enable_progress_bar=False,
        enable_model_summary=False, enable_checkpointing=False, val_check_interval=4,
        limit_val_batches=1, num_sanity_val_steps=1, default_root_dir=str(tmp_path),
    )
    trainer.fit(TinyModule(), _loader(), _loader())
    return json.loads(out.read_text())


def test_timing_callback_records_validation_and_steps(tmp_path):
    data = _timing_fit(tmp_path)
    assert data["optimizer_steps"] == 6 and data["global_step"] == 6
    # val every 4 batches = every 2 optimizer steps; the sanity check is kept apart
    assert data["validation_at_steps"] == [2, 4, 6]
    assert len(data["validation_seconds"]) == 3
    assert data["sanity_check_seconds"] is not None
    assert data["optimizer_steps_per_sec"] > 0
    assert data["train_seconds_without_validation"] <= data["fit_seconds"]
    assert data["peak_gpu_memory_allocated_bytes"] is None  # CPU run


def test_timing_callback_no_gpu_memory_for_cpu_trainer_when_cuda_available(tmp_path, monkeypatch):
    """CUDA available (as on Kaggle) but the trainer runs on CPU: GPU memory must be None and
    no torch.cuda memory function may be called."""
    calls = []

    def fail(*args, **kwargs):
        calls.append(args)
        raise AssertionError("torch.cuda memory API called for a CPU trainer")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for name in ("reset_peak_memory_stats", "max_memory_allocated", "max_memory_reserved"):
        monkeypatch.setattr(torch.cuda, name, fail)
    data = _timing_fit(tmp_path)
    assert torch.cuda.is_available()
    assert data["peak_gpu_memory_allocated_bytes"] is None
    assert data["peak_gpu_memory_reserved_bytes"] is None
    assert data["optimizer_steps"] == 6 and calls == []


def test_run_meta_no_gpu_memory_for_cpu_trainer_when_cuda_available(tmp_path, monkeypatch):
    """CUDA available but the trainer runs on CPU: run_meta.json reports GPU memory as None
    (also after a resume), and no torch.cuda memory function is called."""
    calls = []

    def fail(*args, **kwargs):
        calls.append(args)
        raise AssertionError("torch.cuda memory API called for a CPU trainer")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for name in ("reset_peak_memory_stats", "max_memory_allocated", "max_memory_reserved"):
        monkeypatch.setattr(torch.cuda, name, fail)
    # environment_info() names the machine's GPU (a real one on Kaggle); fake it here.
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "Tesla T4")
    out = tmp_path / "pilot" / "run_cpu"
    cb = PilotRunMetaCallback(out_dir=str(out), seed=2, batch_size_per_device=4,
                              compute_dataset_counts=False)
    trainer, _ = _trainer(tmp_path, 4, [cb])
    trainer.fit(TinyModule(), _loader(), _loader())
    meta = json.load(open(out / "run_meta.json"))
    assert meta["peak_gpu_memory_bytes"] is None and meta["peak_gpu_memory_gib"] is None
    assert meta["gpu_name"] == "Tesla T4"  # machine info, independent of the trainer device
    ckpt = torch.load(tmp_path / "checkpoints" / "last.ckpt", weights_only=False)
    states = [v for k, v in ckpt["callbacks"].items() if "PilotRunMetaCallback" in k]
    assert states and states[0]["peak_gpu_memory_bytes"] is None

    cb2 = PilotRunMetaCallback(out_dir=str(out), seed=2, batch_size_per_device=4,
                               compute_dataset_counts=False)
    trainer2, _ = _trainer(tmp_path, 6, [cb2])
    trainer2.fit(TinyModule(), _loader(), _loader(),
                 ckpt_path=str(tmp_path / "checkpoints" / "last.ckpt"))
    meta2 = json.load(open(out / "run_meta.json"))
    assert meta2["resumes"] == 1 and meta2["peak_gpu_memory_bytes"] is None
    assert calls == []


def test_batch_num_items_and_format_progress():
    from types import SimpleNamespace

    from src.pilot.callbacks import batch_num_items, format_progress

    assert batch_num_items(SimpleNamespace(item_ids=[1, 2, 3])) == 3
    assert batch_num_items(torch.zeros(5, 2)) == 5
    assert batch_num_items({"a": torch.zeros(4)}) == 4
    assert batch_num_items([0, 1]) == 2
    assert batch_num_items([torch.zeros(6, 2), torch.zeros(6)]) == 6
    assert batch_num_items(object()) == 0
    msg = format_progress(100, 120.0, total=400)
    assert msg == "[progress] 100 items (25.0%) in 2.0 min, 50.0 items/min, ETA 6.0 min"
    assert format_progress(0, 0.0) == "[progress] 0 items in 0.0 min, 0.0 items/min"


def test_predict_progress_callback_counts_items(capsys):
    from src.pilot.callbacks import PilotPredictProgressCallback

    class Tiny(LightningModule):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(2, 1)

        def predict_step(self, batch, batch_idx):
            return self.lin(batch[0])

    loader = DataLoader(TensorDataset(torch.zeros(10, 2)), batch_size=4)
    cb = PilotPredictProgressCallback(every_n_batches=2, total_items=10)
    trainer = Trainer(accelerator="cpu", devices=1, logger=False, enable_progress_bar=False,
                      enable_checkpointing=False, callbacks=[cb])
    trainer.predict(Tiny(), loader)
    out = capsys.readouterr().out
    assert cb.items == 10 and cb.batches == 3
    assert "[progress] 8 items (80.0%)" in out
    assert "[progress] 10 items (100.0%)" in out and "(done)" in out
