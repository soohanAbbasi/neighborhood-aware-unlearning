"""The pre-registered OOM rule (CLAUDE.md) keeps validation, early stopping, checkpoints,
logging and the effective batch at the same optimizer steps as the repo config."""

import os
import re

import pytest
import torch

import src.utils  # noqa: F401  (import order: avoids a circular import in the repo)
from src.pilot import train_run as T

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DL = "data_loading.train_dataloader_config.dataloader"


def _compose(extra):
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from omegaconf import OmegaConf

    cmd = T.train_command("/d", "/s.pt", "/run", 2, extra=extra)
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=os.path.join(REPO, "configs"), version_base="1.3"):
        cfg = compose(config_name="train", overrides=[c for c in cmd[3:] if not c.startswith("hydra.")])
    return OmegaConf.to_container(cfg, resolve=False)


def _flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flat(v, key + "."))
        else:
            out[key] = v
    return out


@pytest.fixture(scope="module")
def configs():
    return _flat(_compose([])), _flat(_compose(T.OOM_RULE_OVERRIDES))


def test_oom_rule_changes_exactly_four_keys(configs):
    base, oom = configs
    changed = {k: (base[k], oom[k]) for k in base if base[k] != oom.get(k)}
    assert set(base) == set(oom)
    assert changed == {
        f"{DL}.batch_size_per_device": (32, 16),
        f"{DL}.collate_fn.max_batch_size": (512, 256),
        "trainer.accumulate_grad_batches": (16, 32),
        "trainer.val_check_interval": (1600, 3200),
    }


def _schedule(c, max_steps=20000):
    acc, vci = c["trainer.accumulate_grad_batches"], c["trainer.val_check_interval"]
    return {
        "validation_steps": T.validation_steps(acc, vci, max_steps),
        "early_stopping": T.early_stopping_steps(acc, vci, c["callbacks.early_stopping.patience"]),
        "users_per_optimizer_step": c[f"{DL}.batch_size_per_device"] * acc,
        "max_windows_per_optimizer_step": c[f"{DL}.collate_fn.max_batch_size"] * acc,
        # Counted in optimizer steps (Lightning _batches_that_stepped / global_step).
        "log_every_n_steps": c["trainer.log_every_n_steps"],
        "max_steps": c["trainer.max_steps"], "min_steps": c["trainer.min_steps"],
    }


def test_validation_and_early_stopping_points_equal(configs):
    base, oom = configs
    a, b = _schedule(base), _schedule(oom)
    assert a == b
    assert a["validation_steps"][:3] == [100, 200, 300]          # every 100 optimizer steps
    assert a["early_stopping"] == {"patience_window_steps": 1000, "earliest_stop_step": 1100}
    assert a["users_per_optimizer_step"] == 512
    # Without the val_check_interval change validation would move to every 50 steps.
    half = T.validation_steps(32, 1600, 300)
    assert half[:2] == [50, 100] and half != a["validation_steps"][:6]


def test_projections_equal(configs):
    base, oom = configs
    for steps in (300, 5000, 10000, 20000):
        p = [T.project_wallclock(steps, 0.5, 300.0, c["trainer.accumulate_grad_batches"],
                                 c["trainer.val_check_interval"]) for c in configs]
        assert p[0] == p[1]


def test_validation_steps_rejects_interval_inside_accumulation():
    with pytest.raises(ValueError, match="not a multiple"):
        T.validation_steps(32, 1600 + 16, 1000)
    assert T.validation_steps(2, 4, 7) == [2, 4, 6]


def test_notebook_comment_matches_rule():
    src = open(os.path.join(REPO, "notebooks", "01_train.py")).read()
    block = re.search(r"# TRAIN_EXTRA = (\[.*?\])\n(?!#\s+\")", src, flags=re.S).group(1)
    listed = eval(re.sub(r"\n#\s*", " ", block))
    assert listed == T.OOM_RULE_OVERRIDES
    assert "\nTRAIN_EXTRA = []" in src  # the rule is not applied by default


def _run(tmp_path, batch, accumulate, val_check_interval, patience=2, max_steps=40):
    """Tiny Lightning fit on an unbounded iterator; global steps at every validation,
    checkpoint and the early-stopping stop."""
    import lightning as L
    from lightning.pytorch.callbacks import Callback, EarlyStopping, ModelCheckpoint
    from torch.utils.data import DataLoader, IterableDataset

    class Endless(IterableDataset):
        def __iter__(self):
            while True:
                yield torch.ones(2)

    class Tiny(L.LightningModule):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(2, 1)

        def training_step(self, b, i):
            return self.lin(b).pow(2).mean()

        def validation_step(self, b, i):
            self.log("val/m", torch.tensor(1.0))  # never improves -> early stopping

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=0.01)

    class Record(Callback):
        steps = []

        def on_validation_end(self, trainer, pl_module):
            self.steps.append(trainer.global_step)

    rec = Record()
    rec.steps = []
    ckpt = ModelCheckpoint(dirpath=str(tmp_path / f"c{batch}_{accumulate}_{val_check_interval}"), monitor="val/m", mode="max",
                           save_top_k=-1, save_on_train_epoch_end=False, filename="{step}")
    trainer = L.Trainer(accelerator="cpu", max_steps=max_steps, accumulate_grad_batches=accumulate,
                        val_check_interval=val_check_interval, limit_val_batches=1,
                        num_sanity_val_steps=0, logger=False, enable_progress_bar=False,
                        enable_model_summary=False,
                        callbacks=[rec, ckpt, EarlyStopping("val/m", patience=patience, mode="max")])
    trainer.fit(Tiny(), DataLoader(Endless(), batch_size=batch), DataLoader(Endless(), batch_size=1))
    saved = sorted(int(f.split("step=")[1].split(".")[0]) for f in os.listdir(ckpt.dirpath))
    return {"validation_steps": rec.steps, "checkpoint_steps": saved, "stop_step": trainer.global_step}


def test_lightning_schedule_equal_under_rule(tmp_path):
    """Same rule at toy scale (batch 4 x accumulate 2, validate every 4 batches vs batch 2 x
    accumulate 4, every 8 batches): validations, checkpoints and the early-stopping stop
    happen at the same optimizer steps, matching validation_steps()."""
    a = _run(tmp_path, batch=4, accumulate=2, val_check_interval=4)
    b = _run(tmp_path, batch=2, accumulate=4, val_check_interval=8)
    assert a == b
    assert a["validation_steps"] == T.validation_steps(2, 4, a["stop_step"]) == [2, 4, 6]
    assert a["stop_step"] == T.early_stopping_steps(2, 4, 2)["earliest_stop_step"] == 6
    # Not scaling val_check_interval would validate twice as often (in optimizer steps).
    c = _run(tmp_path, batch=2, accumulate=4, val_check_interval=4)
    assert c["validation_steps"] == [1, 2, 3] and c["stop_step"] == 3
