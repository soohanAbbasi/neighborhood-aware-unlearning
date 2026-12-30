"""Unit tests for src/pilot/callbacks.py and the cpu/progress overrides of 00_prepare."""

import os

import pytest
import torch

from src.pilot import callbacks as C
from src.pilot import prepare as P

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_batch_size_of_variants():
    class ItemDataLike:
        item_ids = torch.arange(5)

    assert C.batch_size_of(ItemDataLike()) == 5
    assert C.batch_size_of(torch.zeros(3, 2)) == 3
    assert C.batch_size_of({"x": torch.zeros(4, 1)}) == 4
    assert C.batch_size_of([torch.zeros(6, 2), torch.zeros(6)]) == 6
    assert C.batch_size_of([1, 2]) == 2


def test_format_progress():
    assert C.format_progress(800, 12101, 240.0) == (
        "[progress] 800 / 12101 items (6.6%) in 4.0 min | 200.0 items/min | ETA 56.5 min")
    assert C.format_progress(10, None, 60.0) == "[progress] 10 items in 1.0 min | 10.0 items/min"


def test_predict_progress_callback_in_trainer(capsys):
    import lightning as L
    from torch.utils.data import DataLoader, TensorDataset

    class Tiny(L.LightningModule):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(2, 1)

        def predict_step(self, batch, batch_idx):
            return self.lin(batch[0])

    loader = DataLoader(TensorDataset(torch.zeros(10, 2)), batch_size=4)
    cb = C.PredictProgress(every_n_batches=2, total_items=10)
    trainer = L.Trainer(accelerator="cpu", devices=1, logger=False, enable_progress_bar=False,
                        enable_model_summary=False, callbacks=[cb])
    preds = trainer.predict(Tiny(), loader)
    out = capsys.readouterr().out
    assert sum(p.shape[0] for p in preds) == 10
    assert "[progress] 8 / 10 items (80.0%)" in out
    assert "[progress] 10 / 10 items (100.0%)" in out and "(done)" in out


def test_accelerator_overrides():
    assert P.accelerator_overrides("gpu") == []
    assert P.accelerator_overrides("cpu") == ["trainer.accelerator=cpu"]
    with pytest.raises(ValueError):
        P.accelerator_overrides("tpu")


def test_progress_overrides():
    assert P.progress_overrides(12101, 5) == [
        "+callbacks.pilot_progress._target_=src.pilot.callbacks.PredictProgress",
        "+callbacks.pilot_progress.total_items=12101",
        "+callbacks.pilot_progress.every_n_batches=5",
        "+callbacks.pilot_progress.every_s=60.0"]


@pytest.mark.parametrize("experiment,extra,progress", [
    ("sem_embeds_inference_flat", ["data_dir=D"] + P.EMBED_OVERRIDES, True),
    ("rkmeans_train_flat", ["data_dir=D", "embedding_path=e.pt", "embedding_dim=8",
                            "num_hierarchies=3", "codebook_width=4"] + P.RKMEANS_TRAIN_OVERRIDES, False),
    ("rkmeans_inference_flat", ["data_dir=D", "embedding_path=e.pt", "embedding_dim=8",
                                "num_hierarchies=3", "codebook_width=4", "ckpt_path=c.ckpt"]
     + P.RKMEANS_INFER_OVERRIDES, True),
])
def test_cpu_and_progress_overrides_compose(experiment, extra, progress):
    """The notebook's cpu-mode overrides compose with the repo configs; fp32 stays fp32."""
    import hydra
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    config_name = "inference" if "inference" in experiment else "train"
    overrides = [f"experiment={experiment}", *extra, *P.accelerator_overrides("cpu")]
    if progress:
        overrides += P.progress_overrides(100, 5)
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=os.path.join(REPO, "configs"), version_base="1.3"):
        cfg = compose(config_name=config_name, overrides=overrides)
    assert cfg.trainer.accelerator == "cpu"
    assert str(cfg.trainer.precision) == "32"
    assert cfg.trainer.devices == 1
    if progress:
        cb = hydra.utils.instantiate(cfg.callbacks.pilot_progress)
        assert isinstance(cb, C.PredictProgress) and cb.total_items == 100
