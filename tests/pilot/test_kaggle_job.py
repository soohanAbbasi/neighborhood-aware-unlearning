import importlib.util
import json
import os

import pytest

from tests.pilot.conftest import REPO_ROOT

_spec = importlib.util.spec_from_file_location(
    "kaggle_job", os.path.join(REPO_ROOT, "scripts", "kaggle_job.py"))
kj = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(kj)


def _nb(*sources):
    return {"cells": [{"cell_type": "markdown", "source": ["RUN = 'not code'"]}] +
            [{"cell_type": "code", "source": s, "outputs": []} for s in sources]}


def test_parse_set_args():
    got = kj.parse_set_args(["RUN=poison_bandwagon_1pct", "SNAPSHOT_EVERY_K=250", "X=None", "Y='a b'"])
    assert got == {"RUN": "poison_bandwagon_1pct", "SNAPSHOT_EVERY_K": 250, "X": None, "Y": "a b"}
    with pytest.raises(ValueError):
        kj.parse_set_args(["RUN"])
    with pytest.raises(ValueError):
        kj.parse_set_args(["1X=2"])


def test_apply_overrides_keeps_comments_and_input():
    nb = _nb(["RUN = \"clean\"            # clean or poison\n", "MODE = \"smoke\"\n", "K = None"],
             "x = 1\nRUN = 'later'")
    out = kj.apply_overrides(nb, {"RUN": "poison_bandwagon_1pct", "K": 250})
    code = out["cells"][1]["source"]
    assert code == ["RUN = 'poison_bandwagon_1pct'            # clean or poison\n",
                    "MODE = \"smoke\"\n", "K = 250"]
    # only the first assignment is rewritten; markdown untouched; input not modified
    assert out["cells"][2]["source"] == "x = 1\nRUN = 'later'"
    assert out["cells"][0]["source"] == ["RUN = 'not code'"]
    assert nb["cells"][1]["source"][0].startswith('RUN = "clean"')
    with pytest.raises(KeyError):
        kj.apply_overrides(nb, {"MISSING": 1})


def test_apply_overrides_on_real_train_notebook():
    with open(os.path.join(REPO_ROOT, "kaggle", "jobs", "01_train", "01_train.ipynb")) as f:
        nb = json.load(f)
    out = kj.apply_overrides(nb, {"RUN": "poison_bandwagon_1pct", "MODE": "full", "SNAPSHOT_EVERY_K": 300})
    text = "".join("".join(c["source"]) for c in out["cells"] if c["cell_type"] == "code")
    assert "RUN = 'poison_bandwagon_1pct'" in text and "MODE = 'full'" in text
    assert "SNAPSHOT_EVERY_K = 300" in text


def test_classify_and_parse_status():
    assert kj.classify_status("KernelWorkerStatus.COMPLETE") == "complete"
    assert kj.classify_status("KernelWorkerStatus.ERROR") == "error"
    assert kj.classify_status("KernelWorkerStatus.CANCEL_ACKNOWLEDGED") == "error"
    assert kj.classify_status("KernelWorkerStatus.RUNNING") == "running"
    assert kj.classify_status("KernelWorkerStatus.QUEUED") == "running"
    assert kj.parse_status_output('u/k has status "KernelWorkerStatus.RUNNING"\n') == \
        ("KernelWorkerStatus.RUNNING", None)
    assert kj.parse_status_output('u/k has status "ERROR"\nFailure message: "boom"\n') == ("ERROR", "boom")
    with pytest.raises(ValueError):
        kj.parse_status_output("nothing")


def test_render_log_and_tail():
    raw = json.dumps([{"stream_name": "stdout", "time": 1.0, "data": "a\n"},
                      {"stream_name": "stderr", "time": 2.0, "data": "b\nc\n"}])
    assert kj.render_log(raw) == "a\nb\nc\n"
    assert kj.render_log(raw[:-1] + ",]") == "a\nb\nc\n"  # trailing comma tolerated
    assert kj.render_log("plain text\n") == "plain text\n"
    assert kj.tail_lines("1\n2\n3\n", 2) == "2\n3"


def test_pytest_result():
    log = "....\n12 passed, 3 skipped in 4.56s\nlater\n== 1 failed, 2 passed in 1.0s ==\n"
    assert kj.pytest_result(log) == "1 failed, 2 passed in 1.0s"
    assert kj.pytest_result("nothing") is None


def test_prepare_checks():
    prepared = {"headline_clean": {"users": 22363, "items": 12101, "interactions": 198500},
                "counts_clean": {"sid_table_shape": [4, 12101]},
                "poison": {"n_spam_users": 226, "target_strategy": "unpopular", "seed": 2},
                "count_warnings": ["interactions: got 198500, expected 198502"]}
    lines = kj.prepare_checks("10 passed in 1.0s\n", prepared)
    joined = "\n".join(lines)
    assert "[OK  ] pytest tests/pilot" in joined
    assert "[OK  ] count users" in joined and "[FAIL] count interactions" in joined
    assert "[OK  ] SID table shape" in joined and "[OK  ] fake users" in joined
    assert "[FAIL] count warning" in joined
    lines = kj.prepare_checks("1 failed in 1.0s\n", None)
    assert lines[0].startswith("[FAIL]") and "PREPARED_OK.json" in lines[1]


def test_find_file(tmp_path):
    (tmp_path / "a" / "b").mkdir(parents=True)
    (tmp_path / "a" / "b" / "x.json").write_text("{}")
    (tmp_path / "a" / "x.json").write_text("{}")
    assert kj.find_file(str(tmp_path), "x.json") == str(tmp_path / "a" / "x.json")
    assert kj.find_file(str(tmp_path), "y.json") is None


def test_sync_notebook_kaggle_metadata():
    nb = {"cells": [], "metadata": {"kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True,
                                               "isInternetEnabled": True, "language": "python"}}}
    cpu = kj.sync_notebook_kaggle_metadata(nb, {"enable_gpu": False, "enable_internet": True,
                                                "machine_shape": ""})
    assert cpu["metadata"]["kaggle"] == {"accelerator": "none", "isGpuEnabled": False,
                                         "isInternetEnabled": True, "language": "python"}
    gpu = kj.sync_notebook_kaggle_metadata(nb, {"enable_gpu": True, "machine_shape": "NvidiaTeslaT4"})
    assert gpu["metadata"]["kaggle"]["accelerator"] == "nvidiaTeslaT4"
    assert gpu["metadata"]["kaggle"]["isGpuEnabled"] is True
    assert nb["metadata"]["kaggle"]["isGpuEnabled"] is True  # input not modified


def test_merged_overrides_and_cpu_job_params():
    assert kj.merged_overrides({"ACCELERATOR": "cpu"}, {}) == {"ACCELERATOR": "cpu"}
    assert kj.merged_overrides({"ACCELERATOR": "cpu"}, {"ACCELERATOR": "gpu"}) == {"ACCELERATOR": "gpu"}
    assert kj.load_job_params("00_prepare_cpu") == {"ACCELERATOR": "cpu"}
    assert kj.load_job_params("00_prepare") == {}
    with open(os.path.join(REPO_ROOT, "kaggle", "jobs", "00_prepare_cpu", "00_prepare.ipynb")) as f:
        nb = json.load(f)
    out = kj.apply_overrides(nb, kj.load_job_params("00_prepare_cpu"))
    code = "".join("".join(c["source"]) for c in out["cells"] if c["cell_type"] == "code")
    assert "ACCELERATOR = 'cpu'" in code
