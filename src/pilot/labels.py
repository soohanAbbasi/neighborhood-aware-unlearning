"""Ground-truth ``is_fake`` labels from the poisoning manifest, with consistency checks."""

from __future__ import annotations

import csv
import json
import os
from typing import Any, Dict

import numpy as np


def load_manifest(path: str) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def compute_is_fake(user_ids: np.ndarray, manifest: Dict[str, Any]) -> np.ndarray:
    """``is_fake`` per user from ``manifest['spam_user_ids']``.

    Cross-checks (any failure raises ``ValueError``):
      * ``user_ids`` has no duplicates;
      * the list rule (id in ``spam_user_ids``) agrees with the threshold rule
        (id > ``max_clean_user_id``) for every user;
      * every spam user id is present in ``user_ids`` (fake users are training users);
      * ``len(spam_user_ids) == n_spam_users`` when the manifest records it.
    """
    user_ids = np.asarray(user_ids, dtype=np.int64)
    if len(np.unique(user_ids)) != len(user_ids):
        raise ValueError("user_ids contain duplicates")
    spam = np.asarray(sorted({int(u) for u in manifest["spam_user_ids"]}), dtype=np.int64)
    if "n_spam_users" in manifest and int(manifest["n_spam_users"]) != len(spam):
        raise ValueError(
            f"manifest n_spam_users={manifest['n_spam_users']} but {len(spam)} unique "
            "spam_user_ids"
        )
    max_clean = int(manifest["max_clean_user_id"])
    by_list = np.isin(user_ids, spam)
    by_threshold = user_ids > max_clean
    mismatch = by_list != by_threshold
    if mismatch.any():
        bad = user_ids[mismatch][:10].tolist()
        raise ValueError(
            f"{int(mismatch.sum())} users disagree between spam_user_ids and "
            f"user_id > max_clean_user_id ({max_clean}); first: {bad}"
        )
    missing = np.setdiff1d(spam, user_ids)
    if missing.size:
        raise ValueError(
            f"{missing.size} spam users are not in the training users; first: "
            f"{missing[:10].tolist()}"
        )
    return by_list


def write_labels_csv(path: str, user_ids: np.ndarray, is_fake: np.ndarray) -> None:
    """Write ``user_id,is_fake`` (0/1), one row per user."""
    user_ids = np.asarray(user_ids, dtype=np.int64)
    is_fake = np.asarray(is_fake, dtype=bool)
    if user_ids.shape != is_fake.shape:
        raise ValueError("user_ids and is_fake must have the same shape")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["user_id", "is_fake"])
        for u, y in zip(user_ids.tolist(), is_fake.tolist()):
            writer.writerow([u, int(y)])
    os.replace(tmp, path)
