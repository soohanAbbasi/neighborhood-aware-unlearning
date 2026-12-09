"""Read GRID-format TFRecord splits (one row per user) and compute dataset counts.

Files are listed like the training datamodule does: ``<split_dir>/*tfrecord.gz`` (top level,
GZIP). Only ``user_id`` and ``sequence_data`` are parsed.

CLI (prints counts as JSON)::

    python -m src.pilot.data <data_dir> [--semantic_id_path <sids.pt>]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

SEQUENCE_FIELD = "sequence_data"
USER_ID_FIELD = "user_id"
SPLITS = ("training", "evaluation", "testing")


def _tf():
    import tensorflow as tf

    tf.config.set_visible_devices([], "GPU")  # keep TensorFlow off the GPU, as the repo does
    return tf


def list_shards(split_dir: str) -> List[str]:
    files = sorted(glob.glob(os.path.join(split_dir, "*tfrecord.gz")))
    if not files:
        raise FileNotFoundError(f"no *tfrecord.gz files in {split_dir}")
    return files


def iter_rows(split_dir: str):
    """Yield ``(user_id, items np.int64[n])`` for every row of a split."""
    tf = _tf()
    description = {
        USER_ID_FIELD: tf.io.VarLenFeature(tf.int64),
        SEQUENCE_FIELD: tf.io.VarLenFeature(tf.int64),
    }
    dataset = tf.data.TFRecordDataset(list_shards(split_dir), compression_type="GZIP")
    for record in dataset:
        example = tf.io.parse_single_example(record, description)
        uid = tf.sparse.to_dense(example[USER_ID_FIELD]).numpy().reshape(-1)
        seq = tf.sparse.to_dense(example[SEQUENCE_FIELD]).numpy().reshape(-1)
        if uid.size != 1:
            raise ValueError(f"row with {uid.size} user_id values in {split_dir}")
        yield int(uid[0]), seq.astype(np.int64)


def read_histories(split_dir: str) -> Tuple[np.ndarray, List[np.ndarray]]:
    """All rows of a split as ``(user_ids sorted ascending, histories aligned to them)``.

    Raises if a user id occurs in more than one row.
    """
    by_user: Dict[int, np.ndarray] = {}
    for uid, seq in iter_rows(split_dir):
        if uid in by_user:
            raise ValueError(f"user_id {uid} occurs in more than one row of {split_dir}")
        by_user[uid] = seq
    user_ids = np.asarray(sorted(by_user), dtype=np.int64)
    return user_ids, [by_user[int(u)] for u in user_ids]


def split_stats(split_dir: str) -> Dict[str, float]:
    lengths: List[int] = []
    items = set()
    max_uid = -1
    for uid, seq in iter_rows(split_dir):
        lengths.append(int(seq.size))
        items.update(seq.tolist())
        max_uid = max(max_uid, uid)
    arr = np.asarray(lengths, dtype=np.int64)
    return {
        "rows": int(arr.size),
        "interactions": int(arr.sum()),
        "unique_items": int(len(items)),
        "min_len": int(arr.min()) if arr.size else 0,
        "max_len": int(arr.max()) if arr.size else 0,
        "mean_len": float(arr.mean()) if arr.size else 0.0,
        "max_user_id": int(max_uid),
    }


def dataset_counts(data_dir: str, semantic_id_path: Optional[str] = None) -> Dict:
    """Per-split stats; with a semantic-ID tensor also the number of items in the catalog."""
    counts: Dict = {"data_dir": os.path.abspath(data_dir)}
    for split in SPLITS:
        split_dir = os.path.join(data_dir, split)
        counts[split] = split_stats(split_dir) if os.path.isdir(split_dir) else None
    if semantic_id_path and os.path.isfile(semantic_id_path):
        import torch

        sid = torch.load(semantic_id_path, map_location="cpu", weights_only=False)
        counts["num_items_in_sid_table"] = int(sid.shape[1])
        counts["sid_table_shape"] = [int(x) for x in sid.shape]
    return counts


def load_sid_table(semantic_id_path: str, num_hierarchies: int):
    """``[num_items, num_hierarchies]`` long tensor from the ``[L, N]`` semantic-ID file."""
    import torch

    sid = torch.load(semantic_id_path, map_location="cpu", weights_only=False)
    if not torch.is_tensor(sid) or sid.ndim != 2 or sid.shape[0] < num_hierarchies:
        raise ValueError(f"unexpected semantic-ID tensor in {semantic_id_path}")
    return sid[:num_hierarchies].t().contiguous().long()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir")
    parser.add_argument("--semantic_id_path", default=None)
    args = parser.parse_args()
    print(json.dumps(dataset_counts(args.data_dir, args.semantic_id_path), indent=2))


if __name__ == "__main__":
    main()
