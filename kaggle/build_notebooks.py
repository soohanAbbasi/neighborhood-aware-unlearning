"""Build the Kaggle .ipynb notebooks from their percent-format .py sources.

    python kaggle/build_notebooks.py          # writes kaggle/<name>.ipynb for every kaggle/0*.py

For every Kaggle CLI job folder ``kaggle/jobs/<name>/`` or ``kaggle/jobs/<name>_<variant>/``
(see scripts/kaggle_job.py), the same notebook is also written there as ``<name>.ipynb``.

Cells start with ``# %%`` (code) or ``# %% [markdown]`` (markdown; each line starts with
``#``). Edit the .py file, then rebuild; tests/pilot/test_build_notebooks.py checks that the
two stay in sync.
"""

from __future__ import annotations

import glob
import json
import os
import sys
from typing import Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))


def parse_cells(source: str) -> List[Dict]:
    """Split percent-format source into ``[{"cell_type", "source"}]`` (text without markers)."""
    cells: List[Dict] = []
    current = None
    for line in source.splitlines():
        if line.startswith("# %%"):
            if current is not None:
                cells.append(current)
            kind = "markdown" if "[markdown]" in line else "code"
            current = {"cell_type": kind, "lines": []}
            continue
        if current is None:  # text before the first marker is ignored
            continue
        if current["cell_type"] == "markdown":
            if line.startswith("# "):
                line = line[2:]
            elif line.startswith("#"):
                line = line[1:]
        current["lines"].append(line)
    if current is not None:
        cells.append(current)
    out = []
    for cell in cells:
        lines = cell["lines"]
        while lines and not lines[0].strip():
            lines.pop(0)
        while lines and not lines[-1].strip():
            lines.pop()
        out.append({"cell_type": cell["cell_type"], "source": "\n".join(lines)})
    return out


def to_notebook(source: str) -> Dict:
    cells = []
    for cell in parse_cells(source):
        text = cell["source"]
        src = [line + "\n" for line in text.split("\n")]
        if src:
            src[-1] = src[-1][:-1]
        entry = {"cell_type": cell["cell_type"], "metadata": {}, "source": src}
        if cell["cell_type"] == "code":
            entry.update({"execution_count": None, "outputs": []})
        cells.append(entry)
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True,
                       "isGpuEnabled": True, "language": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def render(source: str) -> str:
    return json.dumps(to_notebook(source), indent=1, ensure_ascii=False) + "\n"


def output_paths(py: str) -> List[str]:
    """Notebook paths written for one ``kaggle/<name>.py`` source."""
    name = os.path.splitext(os.path.basename(py))[0]
    outs = [py[:-3] + ".ipynb"]
    jobs = os.path.join(os.path.dirname(py), "jobs")
    for job_dir in sorted(glob.glob(os.path.join(jobs, name)) + glob.glob(os.path.join(jobs, name + "_*"))):
        if os.path.isdir(job_dir):
            outs.append(os.path.join(job_dir, name + ".ipynb"))
    return outs


def main() -> int:
    for py in sorted(glob.glob(os.path.join(HERE, "0*.py"))):
        with open(py, encoding="utf-8") as f:
            text = render(f.read())
        for out in output_paths(py):
            with open(out, "w", encoding="utf-8") as f:
                f.write(text)
            print("wrote", os.path.relpath(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
