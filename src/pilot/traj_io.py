"""Read/write ``loss_traj.npz``."""

from __future__ import annotations

import os
from typing import Dict, Optional

import numpy as np

LEVEL_NAMES_4 = ("level1", "level2", "level3", "collision")


def save_loss_traj(
    path: str,
    loss_traj: np.ndarray,
    user_ids: np.ndarray,
    snapshot_steps: np.ndarray,
    history_length: np.ndarray,
    num_windows: Optional[np.ndarray] = None,
) -> None:
    """Validate shapes and write ``loss_traj.npz``.

    Keys: ``loss_traj`` float16 ``[num_users, num_snapshots, num_levels]``, ``user_ids``,
    ``snapshot_steps`` (also stored as ``checkpoint_steps``, the name used in CLAUDE.md),
    ``history_length``, ``num_windows`` and ``level_names``.
    """
    loss_traj = np.asarray(loss_traj)
    user_ids = np.asarray(user_ids, dtype=np.int64)
    snapshot_steps = np.asarray(snapshot_steps, dtype=np.int64)
    history_length = np.asarray(history_length, dtype=np.int64)
    if loss_traj.ndim != 3:
        raise ValueError(f"loss_traj must be 3-D, got shape {loss_traj.shape}")
    num_users, num_snaps, num_levels = loss_traj.shape
    if user_ids.shape != (num_users,):
        raise ValueError(f"user_ids shape {user_ids.shape} != ({num_users},)")
    if history_length.shape != (num_users,):
        raise ValueError(f"history_length shape {history_length.shape} != ({num_users},)")
    if snapshot_steps.shape != (num_snaps,):
        raise ValueError(f"snapshot_steps shape {snapshot_steps.shape} != ({num_snaps},)")
    if len(np.unique(user_ids)) != num_users:
        raise ValueError("user_ids contain duplicates")
    if num_windows is None:
        num_windows = np.clip(history_length - 1, 0, None)
    num_windows = np.asarray(num_windows, dtype=np.int64)
    if num_windows.shape != (num_users,):
        raise ValueError(f"num_windows shape {num_windows.shape} != ({num_users},)")
    level_names = (
        np.array(LEVEL_NAMES_4)
        if num_levels == 4
        else np.array([f"level{i + 1}" for i in range(num_levels)])
    )
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez_compressed(
        tmp,
        loss_traj=loss_traj.astype(np.float16),
        user_ids=user_ids,
        snapshot_steps=snapshot_steps,
        checkpoint_steps=snapshot_steps,
        history_length=history_length,
        num_windows=num_windows,
        level_names=level_names,
    )
    os.replace(tmp, path)


def load_loss_traj(path: str) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}
