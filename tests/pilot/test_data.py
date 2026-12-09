import numpy as np
import pytest
import torch

pytest.importorskip("tensorflow")

from src.pilot.data import dataset_counts, load_sid_table, read_histories  # noqa: E402
from tests.pilot.conftest import write_tfrecords  # noqa: E402


def test_read_histories_sorted_and_counts(tmp_path):
    rows = [(9, [1, 2, 3]), (2, [4]), (5, [5, 6, 7, 8]), (11, [1, 1])]
    write_tfrecords(str(tmp_path / "training"), rows, rows_per_shard=2)
    user_ids, hist = read_histories(str(tmp_path / "training"))
    assert user_ids.tolist() == [2, 5, 9, 11]
    assert [h.tolist() for h in hist] == [[4], [5, 6, 7, 8], [1, 2, 3], [1, 1]]
    torch.save(torch.zeros(4, 9, dtype=torch.long), tmp_path / "sid.pt")
    counts = dataset_counts(str(tmp_path), str(tmp_path / "sid.pt"))
    assert counts["training"]["rows"] == 4
    assert counts["training"]["interactions"] == 10
    assert counts["training"]["unique_items"] == 8
    assert counts["training"]["max_user_id"] == 11
    assert counts["evaluation"] is None and counts["num_items_in_sid_table"] == 9


def test_read_histories_rejects_duplicate_users(tmp_path):
    write_tfrecords(str(tmp_path / "training"), [(1, [1, 2]), (1, [3, 4])])
    with pytest.raises(ValueError):
        read_histories(str(tmp_path / "training"))


def test_load_sid_table(tmp_path):
    sid = torch.arange(20).view(4, 5)
    torch.save(sid, tmp_path / "s.pt")
    table = load_sid_table(str(tmp_path / "s.pt"), 4)
    assert table.shape == (5, 4) and table[2].tolist() == [2, 7, 12, 17]
    with pytest.raises(ValueError):
        load_sid_table(str(tmp_path / "s.pt"), 5)
    assert np.array_equal(load_sid_table(str(tmp_path / "s.pt"), 3)[0].numpy(), [0, 5, 10])
