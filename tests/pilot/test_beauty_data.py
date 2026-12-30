"""Unit tests for src/pilot/beauty_data.py on toy data."""

import glob
import gzip
import json
import os
import random
from collections import defaultdict

import pytest

from src.pilot import beauty_data as bd


# ---------------------------------------------------------------------------
# P5 reference code, copied verbatim from preprocess/data_preprocess_amazon.ipynb
# (https://github.com/jeykigung/P5), used only to check the port.
# ---------------------------------------------------------------------------


def p5_check_Kcore(user_items, user_core, item_core):
    user_count = defaultdict(int)
    item_count = defaultdict(int)
    for user, items in user_items.items():
        for item in items:
            user_count[user] += 1
            item_count[item] += 1

    for user, num in user_count.items():
        if num < user_core:
            return user_count, item_count, False
    for item, num in item_count.items():
        if num < item_core:
            return user_count, item_count, False
    return user_count, item_count, True


def p5_filter_Kcore(user_items, user_core, item_core):
    user_count, item_count, isKcore = p5_check_Kcore(user_items, user_core, item_core)
    while not isKcore:
        for user, num in user_count.items():
            if user_count[user] < user_core:
                user_items.pop(user)
            else:
                for item in user_items[user]:
                    if item_count[item] < item_core:
                        user_items[user].remove(item)
        user_count, item_count, isKcore = p5_check_Kcore(user_items, user_core, item_core)
    return user_items


def p5_get_interaction(datas):
    user_seq = {}
    for data in datas:
        user, item, time = data
        if user in user_seq:
            user_seq[user].append((item, time))
        else:
            user_seq[user] = []
            user_seq[user].append((item, time))

    for user, item_time in user_seq.items():
        item_time.sort(key=lambda x: x[1])
        items = []
        for t in item_time:
            items.append(t[0])
        user_seq[user] = items
    return user_seq


# ---------------------------------------------------------------------------
# Parsing and sequences
# ---------------------------------------------------------------------------


def test_parse_line_json_and_python_literal():
    assert bd.parse_line(b'{"asin": "A", "price": 1.5}') == {"asin": "A", "price": 1.5}
    assert bd.parse_line(b"{'asin': 'B', 'categories': [['Beauty']]}") == {
        "asin": "B", "categories": [["Beauty"]]}


def test_parse_line_refuses_code():
    with pytest.raises(ValueError):
        bd.parse_line(b"__import__('os').getcwd()")


def test_read_interactions_drops_non_positive_ratings_and_keeps_file_order():
    recs = [{"reviewerID": "u1", "asin": "a", "unixReviewTime": "5", "overall": 4.0},
            {"reviewerID": "u2", "asin": "b", "unixReviewTime": 3, "overall": 0.0},
            {"reviewerID": "u1", "asin": "c", "unixReviewTime": 1, "overall": 1.0}]
    assert bd.read_interactions(recs) == [("u1", "a", 5), ("u1", "c", 1)]


def test_user_sequences_order_and_stable_tie_break():
    inter = [("u2", "x", 7), ("u1", "a", 5), ("u1", "b", 5), ("u2", "y", 1), ("u1", "c", 2),
             ("u1", "d", 5)]
    got = bd.user_sequences(inter)
    assert list(got) == ["u2", "u1"]  # first-appearance order
    assert got["u1"] == ["c", "a", "b", "d"]  # equal times keep file order
    assert got["u2"] == ["y", "x"]
    assert got == p5_get_interaction(inter)


def test_filter_kcore_matches_p5_verbatim_on_random_data():
    rng = random.Random(0)
    for trial in range(200):
        user_items = {f"u{u}": [f"i{rng.randrange(12)}" for _ in range(rng.randrange(1, 9))]
                      for u in range(rng.randrange(1, 15))}
        expected = p5_filter_Kcore({u: list(v) for u, v in user_items.items()}, 3, 3)
        before = {u: list(v) for u, v in user_items.items()}
        got = bd.filter_kcore(user_items, 3, 3)
        assert got == expected and list(got) == list(expected), trial
        assert user_items == before  # input is not modified
        assert bd.is_kcore(got, 3, 3)


def test_filter_kcore_is_noop_on_kcore_data():
    ui = {"u1": ["a", "b"], "u2": ["b", "a"]}
    assert bd.filter_kcore(ui, 2, 2) == ui


def test_assign_ids_first_appearance_zero_based():
    ui = {"u9": ["c", "a"], "u1": ["a", "b", "c"], "u5": ["d"]}
    user2id, item2id = bd.assign_ids(ui)
    assert user2id == {"u9": 0, "u1": 1, "u5": 2}
    assert item2id == {"c": 0, "a": 1, "b": 2, "d": 3}


def test_split_rows_short_and_truncated():
    assert bd.split_rows([1, 2, 3, 4, 5]) == {
        "training": [1, 2, 3], "evaluation": [1, 2, 3, 4], "testing": [1, 2, 3, 4, 5]}
    seq = list(range(30))
    rows = bd.split_rows(seq)
    assert rows["training"] == seq[:-2]  # not truncated
    assert rows["evaluation"] == list(range(8, 29)) and len(rows["evaluation"]) == 21
    assert rows["testing"] == list(range(9, 30)) and len(rows["testing"]) == 21
    assert bd.split_rows(list(range(21)))["testing"] == list(range(21))


# ---------------------------------------------------------------------------
# Item text
# ---------------------------------------------------------------------------


def test_item_text_grid_template():
    meta = {"asin": "A", "title": "OPI Nail Lacquer", "brand": "OPI", "price": 12.0,
            "categories": [["Beauty", "Makeup", "Nails"], ["Other"]], "description": "x"}
    assert bd.item_text(meta) == ("Title: OPI Nail Lacquer; Brand: OPI; "
                                  "Categories: ['Beauty', 'Makeup', 'Nails']; Price: 12.0; ")


def test_item_text_missing_fields():
    assert bd.item_text({"categories": [["Beauty", "Fragrance", "Women's"]]}) == (
        "Title: nan; Brand: Unknown; Categories: ['Beauty', 'Fragrance', \"Women's\"]; "
        "Price: nan; ")
    assert bd.item_text({"brand": "", "price": 3.04}) == (
        "Title: nan; Brand: ; Categories: []; Price: 3.04; ")


def test_read_meta_later_duplicate_wins(tmp_path):
    path = tmp_path / "meta.json.gz"
    _write_gz(path, [{"asin": "A", "title": "old"}, {"asin": "B", "title": "b"},
                     {"asin": "A", "title": "new"}], python_literal=True)
    assert bd.read_meta(str(path), ["A"]) == {"A": {"asin": "A", "title": "new"}}


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------


def test_file_record_size_and_sha256(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(b"abc")
    rec = bd.file_record(str(p), "https://example.org/f.bin")
    assert rec == {"file": "f.bin", "url": "https://example.org/f.bin", "size_bytes": 3,
                   "sha256": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"}


def test_counts_and_errors():
    counts = bd.counts_of([[0, 1], [1, 2, 2]])
    assert counts == {"users": 2, "items": 3, "interactions": 5}
    assert bd.count_errors(counts, {"users": 2, "items": 4, "interactions": 5}) == [
        "items: got 3, expected 4"]


# ---------------------------------------------------------------------------
# Build on a toy dataset
# ---------------------------------------------------------------------------


def _write_gz(path, records, python_literal=False):
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in records:
            f.write((repr(r) if python_literal else json.dumps(r)) + "\n")


def _toy_raw(tmp_path):
    """6 users: 5 review all of items I0..I4 (time order differs); 'drop' has 1 review."""
    rng = random.Random(1)
    items = [f"I{k}" for k in range(5)]
    reviews = []
    for u in range(5):
        for k, it in enumerate(rng.sample(items, 5)):
            reviews.append({"reviewerID": f"U{u}", "asin": it, "unixReviewTime": 100 + k,
                            "overall": 5.0})
    reviews.insert(3, {"reviewerID": "drop", "asin": "I0", "unixReviewTime": 1, "overall": 5.0})
    rng.shuffle(reviews)
    _write_gz(tmp_path / "reviews.json.gz", reviews)
    meta = [{"asin": i, "title": f"title {i}", "price": 1.0, "categories": [["Beauty"]]}
            for i in items] + [{"asin": "OTHER", "title": "x"}]
    _write_gz(tmp_path / "meta.json.gz", meta, python_literal=True)
    return str(tmp_path / "reviews.json.gz"), str(tmp_path / "meta.json.gz"), reviews


def _read_split(split_dir, key):
    import tensorflow as tf

    rows = {}
    for f in glob.glob(os.path.join(split_dir, "*.tfrecord.gz")):
        for rec in tf.data.TFRecordDataset(f, compression_type="GZIP"):
            fe = tf.train.Example.FromString(rec.numpy()).features.feature
            if key == "id":
                rows[fe["id"].int64_list.value[0]] = fe["text"].bytes_list.value[0].decode()
            else:
                rows[fe["user_id"].int64_list.value[0]] = list(fe["sequence_data"].int64_list.value)
    return rows


def test_build_toy_dataset(tmp_path):
    reviews_path, meta_path, reviews = _toy_raw(tmp_path)
    out = tmp_path / "beauty"
    expected = {"users": 5, "items": 5, "interactions": 25}
    report = bd.build(reviews_path, meta_path, str(out), expected=expected,
                      split_rows_per_shard=2, item_rows_per_shard=2)
    assert report["counts"] == expected
    assert report["kcore_filter_was_noop"] is False  # user 'drop' removed
    assert report["split_interactions"] == {"training": 15, "evaluation": 20, "testing": 25}

    # GRID shard names and layout: partition_<k> holds ids [k*n, k*n+n).
    assert sorted(os.listdir(out / "training")) == [
        "partition_0.tfrecord.gz", "partition_1.tfrecord.gz", "partition_2.tfrecord.gz"]
    assert sorted(os.listdir(out / "items")) == [
        "data_0.tfrecord.gz", "data_1.tfrecord.gz", "data_2.tfrecord.gz"]

    maps = json.load(open(out / "datamaps.json"))
    # Users in first-appearance order of the (filtered) reviews file.
    order = []
    for r in reviews:
        if r["reviewerID"] != "drop" and r["reviewerID"] not in order:
            order.append(r["reviewerID"])
    assert maps["user2id"] == {u: k for k, u in enumerate(order)}

    # Expected chronological sequences in id space.
    by_user = defaultdict(list)
    for r in reviews:
        by_user[r["reviewerID"]].append((r["unixReviewTime"], r["asin"]))
    item2id = maps["item2id"]
    testing = _read_split(out / "testing", "user_id")
    training = _read_split(out / "training", "user_id")
    for user, uid in maps["user2id"].items():
        seq = [item2id[a] for _, a in sorted(by_user[user])]
        assert testing[uid] == seq
        assert training[uid] == seq[:-2]
    # Items numbered by first appearance over users in id order.
    first = []
    for uid in range(5):
        for i in testing[uid]:
            if i not in first:
                first.append(i)
    assert first == list(range(5))

    texts = _read_split(out / "items", "id")
    assert texts == {iid: f"Title: title {a}; Brand: Unknown; Categories: ['Beauty']; Price: 1.0; "
                     for a, iid in item2id.items()}
    assert not [p for p in os.listdir(tmp_path) if p.startswith(".beauty_build_")]


def test_build_output_readable_by_repo_iterator(tmp_path):
    # Same import order as src/train.py (src.utils first); importing iterators first
    # hits a circular import in the repo.
    import src.utils  # noqa: F401
    from src.data.loading.components.iterators import TFRecordIterator

    reviews_path, meta_path, _ = _toy_raw(tmp_path)
    out = tmp_path / "beauty"
    bd.build(reviews_path, meta_path, str(out),
             expected={"users": 5, "items": 5, "interactions": 25})
    it = TFRecordIterator()
    it.update_list_of_file_paths(sorted(glob.glob(str(out / "testing" / "*.tfrecord.gz"))))
    it.should_shuffle_rows = False
    rows = list(it.iterrows())
    assert len(rows) == 5
    assert set(rows[0]) == {"user_id", "sequence_data"}


def test_build_stops_on_count_mismatch_and_writes_nothing(tmp_path):
    reviews_path, meta_path, _ = _toy_raw(tmp_path)
    out = tmp_path / "beauty"
    with pytest.raises(ValueError, match="users: got 5, expected 6"):
        bd.build(reviews_path, meta_path, str(out),
                 expected={"users": 6, "items": 5, "interactions": 25})
    assert not out.exists()
    assert not [p for p in os.listdir(tmp_path) if p.startswith(".beauty_build_")]


def test_build_stops_on_missing_metadata(tmp_path):
    reviews_path, _, _ = _toy_raw(tmp_path)
    meta = tmp_path / "meta_partial.json.gz"
    _write_gz(meta, [{"asin": "I0", "title": "t"}], python_literal=True)
    with pytest.raises(ValueError, match="4 items have no metadata"):
        bd.build(reviews_path, str(meta), str(tmp_path / "beauty"),
                 expected={"users": 5, "items": 5, "interactions": 25})
    assert not (tmp_path / "beauty").exists()


def test_build_refuses_non_empty_out_dir(tmp_path):
    reviews_path, meta_path, _ = _toy_raw(tmp_path)
    out = tmp_path / "beauty"
    out.mkdir()
    (out / "keep.txt").write_text("x")
    with pytest.raises(FileExistsError):
        bd.build(reviews_path, meta_path, str(out), expected=None)


def _toy_raw_dir(tmp_path):
    reviews_path, meta_path, _ = _toy_raw(tmp_path)
    raw = tmp_path / "raw"
    raw.mkdir()
    os.replace(reviews_path, raw / bd.REVIEWS_FILE)
    os.replace(meta_path, raw / bd.META_FILE)
    return raw


def test_main_stops_on_sha256_mismatch(tmp_path, capsys):
    raw = _toy_raw_dir(tmp_path)  # toy files: hashes differ from the real files
    rc = bd.main([str(tmp_path / "beauty"), "--raw-dir", str(raw)])
    assert rc == 1
    out = capsys.readouterr().out
    assert "STOP: downloaded file differs" in out and bd.REVIEWS_FILE in out
    assert not (tmp_path / "beauty").exists()


def test_main_reports_stop_on_count_mismatch(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(bd, "EXPECTED_SHA256", {})  # toy files: skip the hash check
    reviews_path, meta_path, _ = _toy_raw(tmp_path)
    raw = tmp_path / "raw"
    raw.mkdir()
    os.replace(reviews_path, raw / bd.REVIEWS_FILE)
    os.replace(meta_path, raw / bd.META_FILE)
    rc = bd.main([str(tmp_path / "beauty"), "--raw-dir", str(raw)])  # real expected counts
    assert rc == 1
    out = capsys.readouterr().out
    assert "STOP: dataset counts differ" in out and "sha256" in out
    assert not (tmp_path / "beauty").exists()
