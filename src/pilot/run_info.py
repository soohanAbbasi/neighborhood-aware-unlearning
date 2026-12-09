"""Environment and git information for run_meta.json / metrics files."""

from __future__ import annotations

import json
import os
import platform
import subprocess
from typing import Any, Dict, Optional

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def git_info(repo_root: str = REPO_ROOT) -> Dict[str, Any]:
    """Commit hash and dirty flag of the repository (``None`` if git is unavailable)."""

    def _run(*args: str) -> Optional[str]:
        try:
            out = subprocess.run(
                ["git", "-C", repo_root, *args],
                capture_output=True,
                text=True,
                timeout=30,
                check=True,
            )
            return out.stdout.strip()
        except Exception:
            return None

    commit = _run("rev-parse", "HEAD")
    status = _run("status", "--porcelain", "--untracked-files=no")
    return {
        "git_commit": commit,
        "git_dirty": None if status is None else bool(status),
    }


def environment_info() -> Dict[str, Any]:
    import torch

    info: Dict[str, Any] = {
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": (
            torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
        ),
        "cuda_available": torch.cuda.is_available(),
        "gpu_count_visible": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "gpu_name": (
            torch.cuda.get_device_name(torch.cuda.current_device())
            if torch.cuda.is_available()
            else None
        ),
    }
    for pkg in ("lightning", "transformers", "torchmetrics"):
        try:
            info[f"{pkg}_version"] = __import__(pkg).__version__
        except Exception:
            info[f"{pkg}_version"] = None
    return info


def write_json(path: str, obj: Dict[str, Any]) -> None:
    """Atomic JSON write."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True, default=str)
    os.replace(tmp, path)
