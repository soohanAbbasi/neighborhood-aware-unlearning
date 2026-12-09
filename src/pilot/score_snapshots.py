"""Offline scorer: per-user, per-level loss trajectories over weights-only snapshots.

For every snapshot (sorted by optimizer step) the TIGER model is loaded, put in eval mode,
and run without gradients over ALL training users with the deterministic "full prefix ->
next item" windows of ``src.pilot.windows``. The per-level CE (``reduction='none'``) is
averaged over each user's windows. Output: ``<pilot.out_dir>/loss_traj.npz`` with
``loss_traj`` float16 ``[num_users, num_snapshots, num_levels]``. Optionally writes
``labels.csv`` from the poisoning manifest (``pilot.write_labels=true``).

Usage (compose with the same experiment/overrides as training)::

    python -m src.pilot.score_snapshots experiment=tiger_train_flat \\
        data_dir=<data_dir> "semantic_id_path='<sids.pt>'" num_hierarchies=4 \\
        pilot.run_name=<run_name> pilot.snapshot_dir=<train_run_dir>/snapshots \\
        [pilot.write_labels=true]
"""

from __future__ import annotations

import glob
import os
import time
from typing import List, Tuple

import hydra
import numpy as np
import rootutils
import torch
from omegaconf import DictConfig, OmegaConf

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.pilot.data import load_sid_table, read_histories  # noqa: E402
from src.pilot.labels import compute_is_fake, load_manifest, write_labels_csv  # noqa: E402
from src.pilot.run_info import environment_info, git_info, write_json  # noqa: E402
from src.pilot.scoring import score_windows  # noqa: E402
from src.pilot.traj_io import save_loss_traj  # noqa: E402
from src.pilot.windows import build_prefix_windows  # noqa: E402
from src.utils.custom_hydra_resolvers import *  # noqa: E402, F401, F403


def discover_snapshots(snapshot_dir: str) -> List[Tuple[int, str]]:
    """``[(global_step, path)]`` sorted by step; raises on duplicate steps."""
    paths = sorted(glob.glob(os.path.join(snapshot_dir, "*.ckpt")))
    if not paths:
        raise FileNotFoundError(f"no *.ckpt snapshots in {snapshot_dir}")
    found = []
    for path in paths:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        found.append((int(ckpt["global_step"]), path))
    found.sort()
    steps = [s for s, _ in found]
    if len(set(steps)) != len(steps):
        raise ValueError(f"duplicate global_step among snapshots: {steps}")
    return found


def load_snapshot_weights(model: torch.nn.Module, path: str) -> None:
    state = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
    result = model.load_state_dict(state, strict=False)
    if result.missing_keys:
        raise RuntimeError(f"snapshot {path} is missing keys: {result.missing_keys[:10]}")
    if result.unexpected_keys:
        print(f"[pilot] {path}: ignoring unexpected keys {result.unexpected_keys[:10]}")


def run(cfg: DictConfig) -> str:
    p = cfg.pilot
    out_dir = str(p.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    sequence_length = int(cfg.sequence_length)
    num_hierarchies = int(cfg.num_hierarchies)
    padding_token = int(cfg.data_loading.train_dataloader_config.dataloader.padding_token)

    user_ids, histories = read_histories(str(p.training_dir))
    lengths = np.asarray([h.size for h in histories], dtype=np.int64)
    print(
        f"[pilot] {len(user_ids)} training users, {int(lengths.sum())} interactions, "
        f"history length min/mean/max = {lengths.min()}/{lengths.mean():.2f}/{lengths.max()}"
    )
    sid_table = load_sid_table(str(cfg.semantic_id_path), num_hierarchies)
    max_item = max(int(h.max()) for h in histories if h.size)
    if max_item >= sid_table.shape[0]:
        raise ValueError(f"item id {max_item} not in the semantic-ID table ({sid_table.shape})")
    windows = build_prefix_windows(lengths)
    print(f"[pilot] {len(windows)} windows (all n-1 prefix windows, {sequence_length}-token trim)")

    snapshots = discover_snapshots(str(p.snapshot_dir))
    print(f"[pilot] {len(snapshots)} snapshots at steps {[s for s, _ in snapshots]}")

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if p.device == "auto" else p.device
    )
    model = hydra.utils.instantiate(cfg.model)
    model.to(device)

    traj = np.empty((len(user_ids), len(snapshots), num_hierarchies), dtype=np.float32)
    counts = None
    t0 = time.time()
    for s, (step, path) in enumerate(snapshots):
        load_snapshot_weights(model, path)
        model.to(device)
        means, counts = score_windows(
            model,
            histories,
            user_ids,
            windows,
            sid_table,
            sequence_length,
            int(p.batch_size),
            device,
            padding_token,
        )
        traj[:, s, :] = means.numpy()
        print(
            f"[pilot] step {step}: mean per-level CE "
            f"{np.nanmean(traj[:, s, :], axis=0).round(4).tolist()} ({time.time() - t0:.0f}s)"
        )

    n_nan_users = int(np.isnan(traj[:, 0, 0]).sum())
    if n_nan_users:
        print(f"[pilot] WARNING: {n_nan_users} users have no window (history < 2); NaN rows")
    traj_path = os.path.join(out_dir, "loss_traj.npz")
    save_loss_traj(
        traj_path,
        traj,
        user_ids,
        np.asarray([s for s, _ in snapshots], dtype=np.int64),
        lengths,
        counts.numpy(),
    )
    print(f"[pilot] wrote {traj_path} with loss_traj shape {traj.shape}")

    labels_info = None
    if p.write_labels:
        manifest = load_manifest(str(p.manifest_path))
        is_fake = compute_is_fake(user_ids, manifest)
        write_labels_csv(os.path.join(out_dir, "labels.csv"), user_ids, is_fake)
        labels_info = {"n_users": int(len(user_ids)), "n_fake": int(is_fake.sum())}
        print(f"[pilot] wrote labels.csv: {labels_info}")

    write_json(
        os.path.join(out_dir, "score_meta.json"),
        {
            "snapshots": [{"step": s, "path": os.path.abspath(pth)} for s, pth in snapshots],
            "num_users": int(len(user_ids)),
            "num_windows": int(len(windows)),
            "sequence_length": sequence_length,
            "num_hierarchies": num_hierarchies,
            "device": str(device),
            "scoring_seconds": time.time() - t0,
            "labels": labels_info,
            "pilot_cfg": OmegaConf.to_container(p, resolve=True),
            **git_info(),
            **environment_info(),
        },
    )
    return traj_path


@hydra.main(version_base="1.3", config_path="../../configs", config_name="pilot_score.yaml")
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
