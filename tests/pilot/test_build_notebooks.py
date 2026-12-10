import glob
import importlib.util
import json
import os

import pytest

from tests.pilot.conftest import REPO_ROOT

_spec = importlib.util.spec_from_file_location(
    "build_notebooks", os.path.join(REPO_ROOT, "kaggle", "build_notebooks.py"))
bn = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bn)


def test_parse_cells():
    src = "header\n# %% [markdown]\n# # Title\n#\n# text\n\n# %%\nx = 1\n\n\n# %%\n# comment\ny = 2\n"
    cells = bn.parse_cells(src)
    assert cells == [
        {"cell_type": "markdown", "source": "# Title\n\ntext"},
        {"cell_type": "code", "source": "x = 1"},
        {"cell_type": "code", "source": "# comment\ny = 2"},
    ]
    nb = bn.to_notebook(src)
    assert nb["nbformat"] == 4 and len(nb["cells"]) == 3
    assert nb["cells"][0]["source"] == ["# Title\n", "\n", "text"]
    assert nb["cells"][1]["outputs"] == [] and "outputs" not in nb["cells"][0]


def test_notebooks_in_sync_with_py_sources():
    sources = sorted(glob.glob(os.path.join(REPO_ROOT, "kaggle", "0*.py")))
    assert sources, "no kaggle notebooks found"
    for py in sources:
        with open(py, encoding="utf-8") as f:
            expected = bn.render(f.read())
        outs = bn.output_paths(py)
        assert outs[0] == py[:-3] + ".ipynb"
        for out in outs:
            with open(out, encoding="utf-8") as f:
                assert f.read() == expected, f"{out}: run python kaggle/build_notebooks.py"
        json.loads(expected)
        compile(open(py, encoding="utf-8").read(), py, "exec")


@pytest.mark.parametrize("job,name,gpu", [("00_prepare", "00_prepare", True),
                                          ("00_prepare_cpu", "00_prepare", False),
                                          ("01_train", "01_train", True)])
def test_job_folders_have_notebook_and_metadata(job, name, gpu):
    job_dir = os.path.join(REPO_ROOT, "kaggle", "jobs", job)
    outs = bn.output_paths(os.path.join(REPO_ROOT, "kaggle", name + ".py"))
    assert os.path.join(job_dir, name + ".ipynb") in outs
    with open(os.path.join(job_dir, "kernel-metadata.json"), encoding="utf-8") as f:
        meta = json.load(f)
    assert meta["code_file"] == name + ".ipynb"
    assert meta["kernel_type"] == "notebook" and meta["language"] == "python"
    assert meta["enable_gpu"] is gpu and meta["enable_internet"] is True and meta["is_private"] is True
    assert meta["enable_tpu"] is False
    assert meta["machine_shape"] == ("NvidiaTeslaT4" if gpu else "")
    if job == "00_prepare_cpu":
        with open(os.path.join(job_dir, "job_params.json"), encoding="utf-8") as f:
            assert json.load(f) == {"ACCELERATOR": "cpu"}


def test_cpu_and_gpu_prepare_share_kernel_id():
    ids = []
    for job in ("00_prepare", "00_prepare_cpu"):
        with open(os.path.join(REPO_ROOT, "kaggle", "jobs", job, "kernel-metadata.json")) as f:
            ids.append(json.load(f)["id"])
    assert ids[0] == ids[1]


def test_01_train_takes_00_prepare_output():
    with open(os.path.join(REPO_ROOT, "kaggle", "jobs", "01_train", "kernel-metadata.json")) as f:
        train = json.load(f)
    with open(os.path.join(REPO_ROOT, "kaggle", "jobs", "00_prepare", "kernel-metadata.json")) as f:
        prep = json.load(f)
    assert prep["id"] in train["kernel_sources"]
