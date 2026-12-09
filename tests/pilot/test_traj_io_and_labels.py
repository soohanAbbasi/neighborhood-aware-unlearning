import csv

import numpy as np
import pytest

from src.pilot.labels import compute_is_fake, write_labels_csv
from src.pilot.traj_io import load_loss_traj, save_loss_traj


def _manifest(**kw):
    m = {"spam_user_ids": [101, 102], "max_clean_user_id": 100, "n_spam_users": 2}
    m.update(kw)
    return m


def test_npz_shapes_dtypes_and_keys(tmp_path):
    traj = np.random.rand(5, 3, 4).astype(np.float32)
    traj[1] = np.nan
    path = str(tmp_path / "run" / "loss_traj.npz")
    save_loss_traj(path, traj, [1, 2, 3, 101, 102], [100, 200, 300], [3, 1, 7, 5, 5])
    d = load_loss_traj(path)
    assert d["loss_traj"].shape == (5, 3, 4) and d["loss_traj"].dtype == np.float16
    assert d["user_ids"].dtype == np.int64 and d["user_ids"].tolist() == [1, 2, 3, 101, 102]
    assert d["snapshot_steps"].tolist() == [100, 200, 300]
    assert d["checkpoint_steps"].tolist() == [100, 200, 300]
    assert d["history_length"].tolist() == [3, 1, 7, 5, 5]
    assert d["num_windows"].tolist() == [2, 0, 6, 4, 4]
    assert d["level_names"].tolist() == ["level1", "level2", "level3", "collision"]
    assert np.isnan(d["loss_traj"][1]).all()
    assert np.allclose(d["loss_traj"][0], traj[0], atol=1e-3)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(loss_traj=np.zeros((2, 3))),
        dict(user_ids=[1, 2, 3]),
        dict(user_ids=[1, 1]),
        dict(snapshot_steps=[1]),
        dict(history_length=[1]),
    ],
)
def test_npz_shape_validation(tmp_path, kwargs):
    args = dict(
        loss_traj=np.zeros((2, 3, 4)), user_ids=[1, 2], snapshot_steps=[1, 2, 3],
        history_length=[2, 2],
    )
    args.update(kwargs)
    with pytest.raises(ValueError):
        save_loss_traj(str(tmp_path / "x.npz"), **args)


def test_labels_consistent_manifest(tmp_path):
    users = np.array([5, 100, 101, 102, 7])
    is_fake = compute_is_fake(users, _manifest())
    assert is_fake.tolist() == [False, False, True, True, False]
    path = tmp_path / "labels.csv"
    write_labels_csv(str(path), users, is_fake)
    rows = list(csv.reader(open(path)))
    assert rows[0] == ["user_id", "is_fake"]
    assert rows[1:] == [["5", "0"], ["100", "0"], ["101", "1"], ["102", "1"], ["7", "0"]]


@pytest.mark.parametrize(
    "users,manifest",
    [
        # a real user above the threshold
        (np.array([5, 101, 102, 103]), _manifest()),
        # a listed spam user below the threshold
        (np.array([5, 99, 101]), _manifest(spam_user_ids=[99, 101])),
        # a spam user missing from the training users
        (np.array([5, 101]), _manifest()),
        # n_spam_users disagrees with the list
        (np.array([5, 101, 102]), _manifest(n_spam_users=3)),
        # duplicate user ids
        (np.array([5, 5, 101, 102]), _manifest()),
    ],
)
def test_labels_cross_check_failures(users, manifest):
    with pytest.raises(ValueError):
        compute_is_fake(users, manifest)
