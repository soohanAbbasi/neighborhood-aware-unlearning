import glob
import importlib.util
import json
import os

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
        with open(py[:-3] + ".ipynb", encoding="utf-8") as f:
            assert f.read() == expected, f"{py}: run python kaggle/build_notebooks.py"
        json.loads(expected)
        compile(open(py, encoding="utf-8").read(), py, "exec")
