"""Hydra wiring (flags default off) and an end-to-end run of the offline scorer on CPU."""

import csv
import json
import os

import numpy as np
import pytest
import torch

pytest.importorskip("tensorflow")
hydra = pytest.importorskip("hydra")
from hydra import compose, initialize_config_dir  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from src.utils.custom_hydra_resolvers import *  # noqa: E402, F401, F403
from tests.pilot.conftest import REPO_ROOT, write_tfrecords  # noqa: E402

CONFIG_DIR = os.path.join(REPO_ROOT, "configs")
BASE = ["experiment=tiger_train_flat", "data_dir=/tmp/d", "semantic_id_path=/tmp/s.pt",
        "num_hierarchies=4"]


def _compose(config_name, overrides):
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base="1.3"):
        return compose(config_name=config_name, overrides=overrides)


def test_pilot_callbacks_off_by_default():
    cfg = _compose("train", BASE)
    assert not any(k.startswith("pilot") for k in cfg.callbacks)
    assert "pilot" not in cfg


def test_pilot_callbacks_enabled_by_flags():
    cfg = _compose("train", BASE + [
        "+callbacks@callbacks.pilot_snapshot=pilot_snapshot",
        "callbacks.pilot_snapshot.every_n_train_steps=50",
        "+callbacks@callbacks.pilot_run_meta=pilot_run_meta",
        "callbacks.pilot_run_meta.out_dir=outputs/pilot/clean",
    ])
    keys = list(cfg.callbacks.keys())
    # the repo's checkpoint callback must stay first (trainer.checkpoint_callback)
    assert keys.index("model_checkpoint") < keys.index("pilot_snapshot")
    snap = cfg.callbacks.pilot_snapshot
    assert snap._target_ == "src.pilot.callbacks.PilotSnapshotCheckpoint"
    assert snap.every_n_train_steps == 50
    assert OmegaConf.to_container(snap)["dirpath"] == "${paths.output_dir}/snapshots"
    meta = cfg.callbacks.pilot_run_meta
    assert meta.out_dir == "outputs/pilot/clean" and meta.seed == 2
    assert meta.batch_size_per_device == 32 and meta.metrics_filename == "metrics.json"
    # the repo's own callbacks are unchanged
    assert cfg.callbacks.model_checkpoint.monitor == "val/recall@5"
    assert cfg.callbacks.model_checkpoint.save_last is True


def _make_dataset(root, num_items=20, seed=0):
    rng = np.random.default_rng(seed)
    data_dir = os.path.join(root, "data")
    clean = [(u, rng.integers(0, num_items, size=int(rng.integers(3, 9))).tolist())
             for u in range(6)]
    spam = [(6, [1, 2, 3, 4]), (7, [5, 1, 6, 1, 7])]
    write_tfrecords(os.path.join(data_dir, "training"), clean + spam)
    sid = torch.tensor(rng.integers(0, 256, size=(4, num_items)), dtype=torch.long)
    sid[0, 0] = 255  # num codes per level = max + 1 = 256, as with the real tokenizer
    sid_path = os.path.join(root, "sid.pt")
    torch.save(sid, sid_path)
    manifest = {"spam_user_ids": [6, 7], "max_clean_user_id": 5, "n_spam_users": 2,
                "target_items": [1]}
    with open(os.path.join(data_dir, "forget_manifest.json"), "w") as f:
        json.dump(manifest, f)
    return data_dir, sid_path, clean + spam


def test_scorer_end_to_end(tmp_path):
    from src.pilot.score_snapshots import run
    from src.pilot.traj_io import load_loss_traj

    data_dir, sid_path, rows = _make_dataset(str(tmp_path))
    snap_dir = tmp_path / "snapshots"
    out_dir = tmp_path / "out"
    cfg = _compose("pilot_score", [
        "experiment=tiger_train_flat", f"data_dir={data_dir}", f"semantic_id_path={sid_path}",
        "num_hierarchies=4", "pilot.run_name=e2e", f"pilot.snapshot_dir={snap_dir}",
        f"pilot.out_dir={out_dir}", "pilot.write_labels=true", "pilot.batch_size=5",
        "pilot.device=cpu",
    ])
    # two weights-only snapshots of the real (unchanged) TIGER config, saved out of order
    model = hydra.utils.instantiate(cfg.model)
    os.makedirs(snap_dir)
    for step, name in ((40, "b.ckpt"), (20, "a2.ckpt")):
        torch.manual_seed(step)
        for p in model.parameters():
            p.data.normal_(0, 0.05)
        torch.save({"global_step": step, "state_dict": model.state_dict()}, snap_dir / name)

    path = run(cfg)
    d = load_loss_traj(path)
    n_users = len(rows)
    assert d["loss_traj"].shape == (n_users, 2, 4) and d["loss_traj"].dtype == np.float16
    assert d["snapshot_steps"].tolist() == [20, 40]
    assert d["user_ids"].tolist() == list(range(n_users))
    assert d["history_length"].tolist() == [len(s) for _, s in sorted(rows)]
    assert d["num_windows"].tolist() == [len(s) - 1 for _, s in sorted(rows)]
    assert np.isfinite(d["loss_traj"]).all()
    # with near-random weights the CE is close to log(256) at every level
    assert np.allclose(d["loss_traj"].astype(np.float32), np.log(256), atol=0.5)

    labels = list(csv.reader(open(out_dir / "labels.csv")))
    assert labels[0] == ["user_id", "is_fake"]
    assert [r[1] for r in labels[1:]] == ["0"] * 6 + ["1", "1"]
    meta = json.load(open(out_dir / "score_meta.json"))
    assert meta["num_windows"] == sum(len(s) - 1 for _, s in rows)
    assert [s["step"] for s in meta["snapshots"]] == [20, 40]


def test_pilot_timing_callback_flag():
    cfg = _compose("train", BASE + [
        "+callbacks@callbacks.pilot_timing=pilot_timing",
        "callbacks.pilot_timing.out_path=/tmp/timing.json",
    ])
    cb = hydra.utils.instantiate(cfg.callbacks.pilot_timing)
    assert type(cb).__name__ == "PilotTimingCallback" and cb.out_path == "/tmp/timing.json"
