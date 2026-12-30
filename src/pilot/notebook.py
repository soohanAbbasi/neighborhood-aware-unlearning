"""Convert a percent-format script (``# %%`` cells) into a Jupyter notebook.

``# %%`` starts a code cell; ``# %% [markdown]`` starts a markdown cell whose lines are
written as ``# text`` comments. Text before the first marker is dropped (a header comment).

    python -m src.pilot.notebook notebooks/00_prepare.py notebooks/00_prepare.ipynb
"""

from __future__ import annotations

import json
import sys
from typing import Dict, List

KERNEL = {"display_name": "Python 3", "language": "python", "name": "python3"}


def _strip_blank(lines: List[str]) -> List[str]:
    while lines and not lines[0].strip():
        lines = lines[1:]
    while lines and not lines[-1].strip():
        lines = lines[:-1]
    return lines


def _source(lines: List[str]) -> List[str]:
    return [line + "\n" for line in lines[:-1]] + lines[-1:]


def percent_to_notebook(text: str) -> Dict:
    cells: List[Dict] = []
    kind = None
    body: List[str] = []

    def flush():
        lines = _strip_blank(body)
        if kind is None or not lines:
            return
        if kind == "markdown":
            lines = [line[2:] if line.startswith("# ") else line.lstrip("#") for line in lines]
            cells.append({"cell_type": "markdown", "metadata": {}, "source": _source(lines)})
        else:
            cells.append({"cell_type": "code", "execution_count": None, "metadata": {},
                          "outputs": [], "source": _source(lines)})

    for line in text.splitlines():
        if line.startswith("# %%"):
            flush()
            kind = "markdown" if "[markdown]" in line else "code"
            body = []
        else:
            body.append(line)
    flush()
    return {"cells": cells, "metadata": {"kernelspec": KERNEL,
                                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 4}


def convert(py_path: str, ipynb_path: str) -> None:
    with open(py_path, encoding="utf-8") as f:
        nb = percent_to_notebook(f.read())
    with open(ipynb_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
        f.write("\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    convert(sys.argv[1], sys.argv[2])
