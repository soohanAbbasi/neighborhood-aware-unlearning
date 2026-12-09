import math
import os
import sys

import pytest

from src.pilot import kaggle_utils as ku


def test_check_gpu():
    ku.check_gpu("Tesla T4", ["sm_50", "sm_75", "sm_80"])
    with pytest.raises(RuntimeError, match="not a Tesla T4"):
        ku.check_gpu("Tesla P100-PCIE-16GB", ["sm_60", "sm_75"])
    with pytest.raises(RuntimeError, match="sm_75"):
        ku.check_gpu("Tesla T4", ["sm_80", "sm_90"])
    with pytest.raises(RuntimeError, match="No CUDA GPU"):
        ku.check_gpu(None, [])


def test_pip_command_and_torch_version():
    cmd = ku.pip_install_command(["a==1"], "/c.txt", python="py")
    assert cmd == ["py", "-m", "pip", "install", "-q", "--no-input", "-c", "/c.txt", "a==1"]
    assert ku.torch_is_usable("2.6.0+cu124") and ku.torch_is_usable("2.10.1")
    assert not ku.torch_is_usable("2.3.1") and not ku.torch_is_usable("x")


def test_session_clock():
    t = [100.0]
    clock = ku.SessionClock(clock=lambda: t[0])
    t[0] = 100.0 + 3723
    assert "1h02m03s" in clock.report("x")
    assert clock.elapsed_hours() == pytest.approx(3723 / 3600)


def _make_grid_layout(root, names=("train", "validation", "test", "items")):
    d = root / "data" / "Beauty"
    for n in names:
        (d / n).mkdir(parents=True)
        (d / n / "part_0.tfrecord.gz").write_bytes(n.encode())
    (d / "meta.json").write_text("{}")
    return d


def test_find_fix_materialize(tmp_path):
    d = _make_grid_layout(tmp_path / "raw")
    found = ku.find_dataset_dir(str(tmp_path / "raw"))
    assert found == str(d)
    mapping = ku.fix_split_names(found)
    assert mapping == {"training": "train", "evaluation": "validation", "testing": "test",
                       "items": "items"}
    assert os.path.islink(d / "training") and os.readlink(d / "training") == "train"
    assert (d / "training" / "part_0.tfrecord.gz").read_bytes() == b"train"
    copied = ku.materialize_dataset(found, str(tmp_path / "out"))
    out = tmp_path / "out"
    assert sorted(os.listdir(out)) == ["evaluation", "items", "meta.json", "testing", "training"]
    assert not os.path.islink(out / "training")
    assert (out / "evaluation" / "part_0.tfrecord.gz").read_bytes() == b"validation"
    assert "meta.json" in copied
    # idempotent: canonical names already present -> no new links
    assert ku.fix_split_names(str(out))["training"] == "training"


def test_fix_split_names_missing(tmp_path):
    d = _make_grid_layout(tmp_path, names=("train", "items"))
    with pytest.raises(FileNotFoundError, match="evaluation"):
        ku.fix_split_names(str(d))
    with pytest.raises(FileNotFoundError):
        ku.find_dataset_dir(str(tmp_path / "nothing_here"))


def test_headline_and_compare():
    counts = {"testing": {"rows": 22363, "interactions": 198502, "unique_items": 12100}}
    h = ku.headline_counts(counts)
    assert h["users"] == 22363 and h["items"] == 12100
    assert h["avg_length"] == pytest.approx(198502 / 22363)
    warnings = ku.compare_counts(h)
    assert warnings == ["items: got 12100, expected 12101"]
    counts["num_items_in_sid_table"] = 12101
    assert ku.compare_counts(ku.headline_counts(counts)) == []


def test_manifest_summary():
    s = ku.manifest_summary({"n_spam_users": 226, "target_items": [5], "spam_user_ids": [1]})
    assert s["n_spam_users"] == 226 and s["target_items"] == [5]
    assert "spam_user_ids" not in s and s["method"] is None


def test_project_runtime():
    rows = ku.project_runtime(steps_per_sec=2.0, validation_seconds=360.0, val_every_steps=100,
                              targets=(5000,), snapshot_counts=(20, 40))
    r = rows[0]
    assert r["train_hours"] == pytest.approx(5000 / 2 / 3600)
    assert r["validations"] == 50
    assert r["validation_hours"] == pytest.approx(5.0)
    assert r["total_hours"] == pytest.approx(5000 / 2 / 3600 + 5.0)
    assert r["K_for_snapshots"] == {20: 250, 40: 125}
    assert r["kaggle_sessions"] == 1 and r["session_hours"] == 8.25
    two = ku.project_runtime(1.0, 360.0, 100, targets=(5000,), session_hours=3.0)[0]
    assert two["kaggle_sessions"] == math.ceil((5000 / 3600 + 5.0) / 3.0)


def test_find_resume_run_dir(tmp_path):
    steps = {}
    for version, step in (("v1", 1200), ("v2", 3400)):
        ckpt = tmp_path / version / "run" / "clean" / "checkpoints" / "last.ckpt"
        ckpt.parent.mkdir(parents=True)
        ckpt.write_bytes(b"x")
        steps[str(ckpt)] = step
    other = tmp_path / "v3" / "run" / "poison" / "checkpoints" / "last.ckpt"
    other.parent.mkdir(parents=True)
    other.write_bytes(b"x")
    steps[str(other)] = 9999
    got = ku.find_resume_run_dir(str(tmp_path), "clean", step_reader=lambda p: steps[p])
    assert got == str(tmp_path / "v2" / "run" / "clean")
    assert ku.find_resume_run_dir(str(tmp_path), "none", step_reader=lambda p: 0) is None


def test_read_global_step(tmp_path):
    torch = pytest.importorskip("torch")
    p = tmp_path / "last.ckpt"
    torch.save({"global_step": 42, "state_dict": {}}, p)
    assert ku.read_global_step(str(p)) == 42


def test_best_checkpoint(tmp_path):
    ck = tmp_path / "checkpoints"
    ck.mkdir()
    (ck / "last.ckpt").write_bytes(b"x")
    best = ck / "checkpoint_epoch=000_step=001200.ckpt"
    best.write_bytes(b"x")
    assert ku.best_checkpoint(str(tmp_path)) == str(best)
    assert ku.best_checkpoint(str(tmp_path), {"best_model_path": str(ck / "last.ckpt")}) == str(ck / "last.ckpt")
    (ck / "checkpoint_epoch=000_step=002400.ckpt").write_bytes(b"x")
    with pytest.raises(FileNotFoundError):
        ku.best_checkpoint(str(tmp_path), {"best_model_path": "/missing.ckpt"})


def test_gate_and_spam_metrics():
    ok, d = ku.gate_check({"test/recall@10": 0.05, "test/ndcg@10": 0.03})
    assert ok and d["pass"]
    assert not ku.gate_check({"test/recall@10": 0.05, "test/ndcg@10": 0.02})[0]
    assert not ku.gate_check({"test/recall@10": 0.0449, "test/ndcg@10": 0.03})[0]
    with pytest.raises(KeyError):
        ku.gate_check({"test/recall@10": 0.05})
    m = {"test/SH@10": 0.1, "test/ASI@5": 0.2, "test/recall@10": 0.3, "test/SHF@10": 0.4}
    assert ku.spam_metrics(m) == {"test/SH@10": 0.1, "test/ASI@5": 0.2}
    assert len(ku.big_text("PASS").splitlines()) == 5 and "#" in ku.big_text("FAIL")


def test_run_with_budget(tmp_path):
    log = tmp_path / "log.txt"
    ok = ku.run_with_budget([sys.executable, "-c", "print('hello')"], None, str(log), echo=False)
    assert ok["returncode"] == 0 and not ok["budget_hit"]
    assert "hello" in log.read_text()
    slow = ku.run_with_budget([sys.executable, "-c", "import time; time.sleep(60)"], 1.0,
                              str(log), grace_seconds=10, echo=False)
    assert slow["budget_hit"] and slow["returncode"] != 0 and slow["seconds"] < 30


def test_gpu_ledger(tmp_path):
    p = str(tmp_path / "sub" / "gpu_time.json")
    assert ku.update_gpu_ledger(p, "s1", "a", 1.0) == pytest.approx(1.0)
    assert ku.update_gpu_ledger(p, "s1", "b", 2.5) == pytest.approx(2.5)  # same session: replaced
    assert ku.update_gpu_ledger(p, "s2", "c", 0.5) == pytest.approx(3.0)
    assert ku.read_json(p)["sessions"]["s1"]["last_label"] == "b"
