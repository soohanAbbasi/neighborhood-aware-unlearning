"""Unit tests for 01_train helpers (src/pilot/train_run.py, TrainTimer, prepare.run timeout)."""

import json
import os
import sys
import tarfile

import pytest
import torch

import src.utils  # noqa: F401  (import order: avoids a circular import in the repo)
from src.pilot import callbacks as C
from src.pilot import prepare as P
from src.pilot import train_run as T

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _data_dir(root, manifest=False):
    for s in T.SPLITS:
        os.makedirs(os.path.join(root, s), exist_ok=True)
        open(os.path.join(root, s, "partition_0.tfrecord.gz"), "wb").write(b"x")
    if manifest:
        open(os.path.join(root, "forget_manifest.json"), "w").write("{}")
    return str(root)


def _prepared(root):
    root.mkdir(parents=True)
    (root / "beauty_sid.pt").write_bytes(b"x")
    (root / "labels.csv").write_text("user_id,is_fake\n")
    return root


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


def test_find_prepared(tmp_path):
    with pytest.raises(RuntimeError, match="no 00_prepare output"):
        T.find_prepared(str(tmp_path))
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "labels.csv").write_text("")  # no beauty_sid.pt next to it
    with pytest.raises(RuntimeError, match="no 00_prepare output"):
        T.find_prepared(str(tmp_path))
    d = _prepared(tmp_path / "generative-rag" / "prepared")
    assert T.find_prepared(str(tmp_path)) == str(d)
    _prepared(tmp_path / "second" / "prepared")
    with pytest.raises(RuntimeError, match="several"):
        T.find_prepared(str(tmp_path))


def test_split_dir_errors(tmp_path):
    assert len(T.split_dir_errors(str(tmp_path / "missing"))) == 4
    d = _data_dir(tmp_path / "beauty")
    assert T.split_dir_errors(d) == []
    assert T.split_dir_errors(d, need_manifest=True) == ["forget_manifest.json missing"]


def test_resolve_data_dir_folder_then_tar(tmp_path):
    prepared = tmp_path / "prepared"
    good = _data_dir(prepared / "beauty")
    assert T.resolve_data_dir(str(prepared), "beauty", str(tmp_path / "x")) == (good, "folder")
    # Folder empty (as in 00_prepare Version 3): use the .tar copy.
    with tarfile.open(str(prepared / "beauty.tar"), "w") as tar:
        tar.add(good, arcname="beauty")
    for s in T.SPLITS:
        os.remove(os.path.join(good, s, "partition_0.tfrecord.gz"))
    path, src = T.resolve_data_dir(str(prepared), "beauty", str(tmp_path / "x"))
    assert (path, src) == (str(tmp_path / "x" / "beauty"), "tar")
    assert T.split_dir_errors(path) == []
    with pytest.raises(RuntimeError, match="missing"):
        T.resolve_data_dir(str(prepared), "beauty_spam_unpopular", str(tmp_path / "x"))


def test_safe_extract_refuses_escaping_members(tmp_path):
    evil = tmp_path / "evil.tar"
    payload = tmp_path / "p.txt"
    payload.write_text("x")
    with tarfile.open(str(evil), "w") as tar:
        tar.add(str(payload), arcname="../escape.txt")
    with pytest.raises(RuntimeError, match="unsafe member"):
        T.safe_extract(str(evil), str(tmp_path / "dest"))
    assert not (tmp_path / "escape.txt").exists()


def _previous_output(root, run="clean", as_tar=False):
    run_dir = root / "run"
    (run_dir / "checkpoints").mkdir(parents=True)
    (run_dir / "checkpoints" / "last.ckpt").write_bytes(b"ckpt")
    (root / "run_info.json").write_text(json.dumps({"run": run, "seed": 2}))
    (root / "pilot_state.json").write_text(json.dumps({"stages": {}}))
    (root / "logs").mkdir()
    (root / "logs" / "train.log").write_text("old train log")
    (root / "logs" / "pytest.log").write_text("old pytest log")
    if as_tar:
        P.tar_dir(str(run_dir), str(root / "run.tar"))
        (run_dir / "checkpoints" / "last.ckpt").unlink()  # folder lost, tar kept
    return root


def test_find_previous_run(tmp_path):
    assert T.find_previous_run(str(tmp_path), "clean") is None
    _prepared(tmp_path / "prep" / "prepared")  # a 00_prepare output is not a 01_train output
    assert T.find_previous_run(str(tmp_path), "clean") is None
    prev = _previous_output(tmp_path / "train-v1")
    assert T.find_previous_run(str(tmp_path), "clean") == str(prev)
    with pytest.raises(RuntimeError, match="RUN='clean'"):
        T.find_previous_run(str(tmp_path), "poison")
    _previous_output(tmp_path / "train-v2")
    with pytest.raises(RuntimeError, match="several"):
        T.find_previous_run(str(tmp_path), "clean")


@pytest.mark.parametrize("as_tar", [False, True])
def test_restore_previous(tmp_path, as_tar):
    prev = _previous_output(tmp_path / "in", as_tar=as_tar)
    out = tmp_path / "out"
    (out / "logs").mkdir(parents=True)
    (out / "logs" / "pytest.log").write_text("this session")
    restored = T.restore_previous(str(prev), str(out))
    assert (out / "run" / "checkpoints" / "last.ckpt").read_bytes() == b"ckpt"
    assert restored[0] == ("run/ (from run.tar)" if as_tar else "run/ (folder)")
    assert "run_info.json" in restored and "pilot_state.json" in restored
    assert (out / "logs" / "train.log").read_text() == "old train log"
    assert (out / "logs" / "pytest.log").read_text() == "this session"


def test_restore_previous_without_checkpoint(tmp_path):
    prev = tmp_path / "in"
    (prev / "run").mkdir(parents=True)
    with pytest.raises(RuntimeError, match="neither"):
        T.restore_previous(str(prev), str(tmp_path / "out"))


def test_run_info_errors():
    a = {"run": "clean", "seed": 2, "sid_sha256": "s", "data_digest": {"training": "d"}}
    assert T.run_info_errors(a, dict(a, prepared_input="/other")) == []
    errors = T.run_info_errors(a, dict(a, sid_sha256="t", data_digest={"training": "e"}))
    assert [e.split(":")[0] for e in errors] == ["sid_sha256", "data_digest"]


def test_state_roundtrip(tmp_path):
    path = str(tmp_path / "pilot_state.json")
    state = T.load_state(path)
    assert state == {"stages": {}} and not T.stage_done(state, "train")
    T.mark_stage(state, "train", done=True, global_step=5)
    T.mark_stage(state, "train", sessions=[1])
    T.save_state(path, state)
    loaded = T.load_state(path)
    assert T.stage_done(loaded, "train") and loaded["stages"]["train"] == {
        "done": True, "global_step": 5, "sessions": [1]}
    assert not os.path.exists(path + ".part")


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def test_train_command():
    cmd = T.train_command("/d", "/s.pt", "/run", 2)
    assert cmd[:4] == [sys.executable, "-m", "src.train", "experiment=tiger_train_flat"]
    for flag in ("data_dir=/d", "semantic_id_path='/s.pt'", "num_hierarchies=4", "seed=2",
                 "hydra.run.dir=/run", "test=False", "trainer.devices=1", "trainer.strategy=auto",
                 "++should_skip_retry=True"):
        assert flag in cmd
    assert not any(c.startswith(("ckpt_path", "trainer.max_steps")) for c in cmd)
    cmd = T.train_command("/d", "/s.pt", "/run", 2, ckpt_path="/run/checkpoints/last.ckpt",
                          max_steps=300, extra=["x=1"])
    assert "ckpt_path='/run/checkpoints/last.ckpt'" in cmd and "trainer.max_steps=300" in cmd
    assert cmd[-1] == "x=1"


def test_decoding_and_eval_command():
    assert T.decoding_overrides(10, False) == []  # repo default: no overrides
    assert T.decoding_overrides(20, True) == ["++model.top_k_for_generation=20",
                                              "++model.should_check_prefix=true"]
    ckpt = "/run/checkpoints/checkpoint_epoch=000_step=000002.ckpt"
    cmd = T.eval_command(ckpt, "/d", "/s.pt", "/out", 20, True)
    assert cmd[1:4] == ["-m", "scripts.eval_ckpt_on_test", "experiment=tiger_train_flat"]
    for flag in (f"ckpt_path='{ckpt}'", "train=False", "test=True", "trainer.deterministic=true",
                 "callbacks.model_checkpoint=null", "callbacks.early_stopping=null",
                 "hydra.run.dir=/out", "++model.top_k_for_generation=20"):
        assert flag in cmd


def _compose(overrides):
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=os.path.join(REPO, "configs"), version_base="1.3"):
        return compose(config_name="train", overrides=overrides, return_hydra_config=True)


def test_train_overrides_compose(tmp_path):
    """The notebook's training command composes; the timer callback instantiates."""
    import hydra

    cmd = T.train_command("/d", "/s.pt", str(tmp_path / "run"), 2, ckpt_path="/c=1.ckpt",
                          max_steps=300, extra=T.timer_overrides(str(tmp_path / "t.json"), 1.8e9))
    cfg = _compose([c for c in cmd[3:] if not c.startswith("hydra.")])
    assert cfg.trainer.devices == 1 and cfg.trainer.strategy == "auto"
    assert cfg.trainer.max_steps == 300 and cfg.ckpt_path == "/c=1.ckpt" and cfg.test is False
    assert cfg.trainer.accumulate_grad_batches == 16 and cfg.trainer.val_check_interval == 1600
    assert cfg.should_skip_retry is True
    cb = hydra.utils.instantiate(cfg.callbacks.pilot_timer)
    assert isinstance(cb, C.TrainTimer) and cb.deadline == 1.8e9


@pytest.mark.parametrize("beam,constrained", [(10, False), (20, True)])
def test_eval_overrides_compose(beam, constrained):
    cmd = T.eval_command("/r/checkpoint_epoch=000_step=000002.ckpt", "/d", "/s.pt", "/o", beam, constrained)
    cfg = _compose([c for c in cmd[3:] if not c.startswith("hydra.")])
    assert cfg.ckpt_path == "/r/checkpoint_epoch=000_step=000002.ckpt"
    assert cfg.callbacks.model_checkpoint is None and cfg.trainer.devices == 1
    assert cfg.model.get("top_k_for_generation", 10) == beam
    assert bool(cfg.model.get("should_check_prefix", False)) == constrained


# ---------------------------------------------------------------------------
# Checkpoints, metrics, gate, projections
# ---------------------------------------------------------------------------


def _ckpts(run_dir, best_names, stored):
    d = run_dir / "checkpoints"
    d.mkdir(parents=True)
    for n in best_names:
        torch.save({}, str(d / n))
    torch.save({"callbacks": {"ModelCheckpoint{'monitor': 'val/recall@5'}": {"best_model_path": stored}}},
               str(d / "last.ckpt"))
    return d


def test_best_checkpoint(tmp_path):
    name = "checkpoint_epoch=000_step=000200.ckpt"
    d = _ckpts(tmp_path / "a", [name], f"/kaggle/working/run/checkpoints/{name}")
    assert T.best_checkpoint(str(tmp_path / "a")) == str(d / name)
    _ckpts(tmp_path / "b", [name], "/x/checkpoint_epoch=000_step=000100.ckpt")
    with pytest.raises(RuntimeError, match="differs"):
        T.best_checkpoint(str(tmp_path / "b"))
    _ckpts(tmp_path / "c", [], "")
    with pytest.raises(RuntimeError, match="expected one"):
        T.best_checkpoint(str(tmp_path / "c"))


def test_read_metrics_csv(tmp_path):
    path = tmp_path / "metrics.csv"
    path.write_text("epoch,step,test/loss,test/ndcg@10,test/recall@10,val/recall@5\n"
                    "0,100,,,,0.03\n"
                    "0,200,5.1,0.031,0.052,\n")
    assert T.read_metrics_csv(str(path)) == {"loss": 5.1, "ndcg@10": 0.031, "recall@10": 0.052}
    with pytest.raises(RuntimeError, match="no train/"):
        T.read_metrics_csv(str(path), prefix="train/")


def test_gate_check_thresholds_and_boundaries():
    assert T.GATE == {"recall@10": 0.045, "ndcg@10": 0.024}  # CLAUDE.md, fixed
    assert T.gate_check({"recall@10": 0.045, "ndcg@10": 0.024})["pass"]  # >= passes
    g = T.gate_check({"recall@10": 0.060, "ndcg@10": 0.0239})
    assert not g["pass"] and g["metrics"]["recall@10"]["pass"] and not g["metrics"]["ndcg@10"]["pass"]
    assert not T.gate_check({"recall@10": 0.06})["pass"]  # missing metric fails


def test_project_wallclock_and_smoke_report():
    p = T.project_wallclock(1000, steps_per_s=0.5, val_s=360, accumulate=16, val_check_interval=1600)
    assert p["validations"] == 10
    assert p["train_h"] == pytest.approx(2000 / 3600) and p["total_h"] == pytest.approx(5600 / 3600)
    status = {"global_step": 300, "opt_steps_per_s": 0.5, "val_seconds": [300, 420],
              "accumulate_grad_batches": 16, "val_check_interval": 1600, "fit_wall_s": 1300}
    r = T.smoke_report(status, horizons=(5000,))
    assert r["seconds_per_validation"] == 360
    assert r["projections"][0]["validations"] == 50
    assert r["projections"][0]["total_h"] == pytest.approx((10000 + 50 * 360) / 3600)
    assert T.smoke_report({"opt_steps_per_s": None, "val_seconds": []})["projections"] == []


# ---------------------------------------------------------------------------
# TrainTimer and run timeout
# ---------------------------------------------------------------------------


def test_steady_rate_and_deadline():
    assert C.steady_rate(10, 30.0, 10.0) == 0.5
    assert C.steady_rate(0, 30.0, 0.0) is None and C.steady_rate(5, 10.0, 10.0) is None
    assert not C.deadline_reached(100.0, 50.0, None)
    assert C.deadline_reached(100.0, 50.0, 150.0)          # 100 + 60 > 150
    assert not C.deadline_reached(100.0, 50.0, 161.0)


def _fit(tmp_path, deadline=None, max_steps=8):
    import lightning as L
    from torch.utils.data import DataLoader, TensorDataset

    class Tiny(L.LightningModule):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(2, 1)

        def training_step(self, batch, i):
            return self.lin(batch[0]).pow(2).mean()

        def validation_step(self, batch, i):
            self.log("val/x", self.lin(batch[0]).mean())

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=0.01)

    ds = TensorDataset(torch.randn(400, 2))
    status = str(tmp_path / "status.json")
    cb = C.TrainTimer(status, deadline_unix=deadline, warmup_steps=1, print_every_s=0)
    trainer = L.Trainer(accelerator="cpu", max_steps=max_steps, accumulate_grad_batches=2,
                        val_check_interval=4, limit_val_batches=2, num_sanity_val_steps=0,
                        callbacks=[cb], logger=False, enable_checkpointing=False,
                        enable_progress_bar=False, enable_model_summary=False)
    trainer.fit(Tiny(), DataLoader(ds, batch_size=2), DataLoader(ds, batch_size=2))
    return trainer, json.load(open(status))


def test_train_timer_runs_to_max_steps(tmp_path):
    trainer, s = _fit(tmp_path)
    assert trainer.global_step == 8 and s["stop_reason"] == "max_steps" and not s["stopped_by_time"]
    assert s["val_count"] == 4 and len(s["interval_seconds"]) == 4  # every 4 batches = 2 steps
    assert s["opt_steps_per_s"] > 0 and s["accumulate_grad_batches"] == 2
    assert s["peak_gpu_mem_allocated_gb"] is None  # CPU


def test_train_timer_stops_at_validation_before_deadline(tmp_path):
    import time

    trainer, s = _fit(tmp_path, deadline=time.time() + 0.001, max_steps=100)
    assert s["stop_reason"] == "time_limit" and s["stopped_by_time"]
    assert trainer.global_step == 2 and s["val_count"] == 1  # stopped at the first validation


def test_run_timeout(tmp_path):
    with pytest.raises(P.CommandTimeout, match="killed after"):
        P.run([sys.executable, "-c", "import time; print('start', flush=True); time.sleep(30)"],
              str(tmp_path / "log.txt"), timeout_s=1.0)
    assert "start" in (tmp_path / "log.txt").read_text()
    P.run([sys.executable, "-c", "print('ok')"], str(tmp_path / "log2.txt"), timeout_s=30)
    with pytest.raises(RuntimeError, match="exit code 3"):
        P.run([sys.executable, "-c", "raise SystemExit(3)"], str(tmp_path / "log3.txt"), timeout_s=30)


def test_notebook_01_in_sync_and_parameters():
    """The .ipynb is generated from the .py; parameters and gate references are as fixed."""
    from src.pilot import notebook as NB

    src_path = os.path.join(REPO, "notebooks", "01_train.py")
    src = open(src_path).read()
    for line in ('RUN = "clean"', 'MODE = "smoke"', "SESSION_LIMIT_H = 9.0", "SMOKE_STEPS = 300",
                 "SEED = 2", "TRAIN_EXTRA = []", "EVAL_EXTRA = []"):
        assert line in src
    nb = json.load(open(os.path.join(REPO, "notebooks", "01_train.ipynb")))
    assert nb == NB.percent_to_notebook(src), \
        "regenerate: python -m src.pilot.notebook notebooks/01_train.py notebooks/01_train.ipynb"


def test_smoke_report_rate_fallback_and_fmt():
    status = {"global_step": 4, "opt_steps_per_s": None, "opt_steps_per_s_incl_warmup": 0.25,
              "val_seconds": [2.0], "accumulate_grad_batches": 2, "val_check_interval": 4}
    r = T.smoke_report(status, horizons=(10,))
    assert r["opt_steps_per_s_used"] == 0.25 and r["rate_source"] == "whole run incl. warm-up"
    assert r["projections"][0]["validations"] == 5
    r = T.smoke_report(dict(status, opt_steps_per_s=0.5), horizons=(10,))
    assert r["opt_steps_per_s_used"] == 0.5 and r["rate_source"] == "after warm-up"
    assert T.fmt(None) == "n/a" and T.fmt(0.12345, ".2f") == "0.12"


def test_best_checkpoint_in_fresh_interpreter(tmp_path):
    """Unpickling a real Lightning checkpoint imports repo modules: best_checkpoint must work
    without the caller importing src.utils first (as in the notebook)."""
    import subprocess

    ckpt_dir = tmp_path / "run" / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    name = "checkpoint_epoch=000_step=000002.ckpt"
    code = (
        "import torch, src.utils\n"
        "from src.data.loading.components.interfaces import SemanticIDDatasetConfig\n"
        f"obj = {{'callbacks': {{'ModelCheckpoint': {{'best_model_path': '/x/{name}'}}}}, "
        "'cfg_class': SemanticIDDatasetConfig}\n"
        f"torch.save(obj, r'{ckpt_dir / 'last.ckpt'}'); torch.save({{}}, r'{ckpt_dir / name}')\n")
    subprocess.run([sys.executable, "-c", code], cwd=REPO, check=True)
    res = subprocess.run([sys.executable, "-c", "from src.pilot import train_run as T; "
                          f"print(T.best_checkpoint(r'{tmp_path / 'run'}'))"],
                         cwd=REPO, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-2000:]
    assert res.stdout.strip().endswith(name)
