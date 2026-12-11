import gzip
import json
import os
import random

import pytest

from src.pilot import mcauley as mc


def _review(user, item, t, overall=5.0):
    return {"reviewerID": user, "asin": item, "unixReviewTime": t, "overall": overall}


def _write_gz(path, records, python_literal=False):
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in records:
            f.write((repr(r) if python_literal else json.dumps(r)) + "\n")


def test_parse_line_json_and_python_literal():
    assert mc.parse_line(b'{"a": 1}') == {"a": 1}
    assert mc.parse_line(b"{'a': 1, 'b': [u'x']}") == {"a": 1, "b": ["x"]}
    with pytest.raises((ValueError, SyntaxError)):
        mc.parse_line(b"__import__('os').system('true')")


def test_read_interactions_drops_nonpositive_ratings():
    recs = [_review("u", "a", 1, 0.0), _review("u", "b", "2", 3.0)]
    assert mc.read_interactions(recs) == [("u", "b", 2)]


def test_get_interaction_stable_time_sort_and_user_order():
    datas = [("u2", "x", 5), ("u1", "c", 3), ("u1", "a", 1), ("u1", "b", 3), ("u2", "y", 5),
             ("u2", "w", 1)]
    out = mc.get_interaction(datas)
    assert list(out) == ["u2", "u1"]                # first-appearance order
    assert out["u1"] == ["a", "c", "b"]              # tie at t=3 keeps file order (c before b)
    assert out["u2"] == ["w", "x", "y"]


def test_filter_kcore_noop_and_removal():
    ok = {"u1": ["a", "b"], "u2": ["a", "b"]}
    assert mc.filter_kcore({k: list(v) for k, v in ok.items()}, 2, 2) == ok
    bad = {"u1": ["a", "b", "c"], "u2": ["a", "b"], "u3": ["a"]}
    out = mc.filter_kcore(bad, user_core=2, item_core=2)
    assert out == {"u1": ["a", "b"], "u2": ["a", "b"]}


def test_id_map_matches_p5_and_restores_global_rng():
    user_items = {"ua": ["i1", "i2"], "ub": ["i2", "i3"], "uc": ["i3", "i1"]}
    random.seed(123)
    before = random.random()
    random.seed(123)
    seqs, maps = mc.id_map(user_items, seed=2022)
    assert random.random() == before  # global RNG untouched
    # reference: P5's code verbatim
    random.seed(2022)
    users = list(user_items)
    random.shuffle(users)
    assert [maps["user2id"][u] for u in users] == [1, 2, 3]
    first = user_items[users[0]]
    assert maps["item2id"][first[0]] == 1 and maps["item2id"][first[1]] == 2
    assert seqs[str(maps["user2id"]["ua"])] == [maps["item2id"]["i1"], maps["item2id"]["i2"]]


def test_leave_one_out_and_grid_rows():
    assert mc.leave_one_out([1, 2, 3, 4]) == {"training": [1, 2], "evaluation": [1, 2, 3],
                                              "testing": [1, 2, 3, 4]}
    with pytest.raises(ValueError):
        mc.leave_one_out([1, 2])
    rows = mc.grid_rows({"2": [3, 1], "1": [1, 2]})
    assert rows == [(0, [0, 1]), (1, [2, 0])]
    assert mc.counts_of(rows) == {"users": 2, "items": 3, "interactions": 4}
    assert mc.acceptance_errors({"users": 2, "items": 3, "interactions": 4},
                                {"users": 2, "items": 3, "interactions": 5}) == \
        ["interactions: got 4, expected 5"]


def test_sha256_and_file_record(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(b"abc")
    rec = mc.file_record(str(p), "http://x/f.bin")
    assert rec == {"file": "f.bin", "url": "http://x/f.bin", "size_bytes": 3,
                   "sha256": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"}


def _toy_raw(tmp_path):
    # 5 users x 5 items, every pair once: exactly 5-core
    users = [f"U{k}" for k in range(5)]
    items = [f"I{k}" for k in range(5)]
    reviews = []
    t = 100
    for u_idx, u in enumerate(users):
        for k in range(5):
            reviews.append(_review(u, items[(u_idx + k) % 5], t))
            t += 1
    random.Random(0).shuffle(reviews)
    _write_gz(tmp_path / "reviews.json.gz", reviews)
    meta = [{"asin": i, "title": f"title {i}"} for i in items] + [{"asin": "OTHER", "title": "x"}]
    _write_gz(tmp_path / "meta.json.gz", meta, python_literal=True)
    return str(tmp_path / "reviews.json.gz"), str(tmp_path / "meta.json.gz")


def test_build_writes_grid_layout_readable_by_pilot_data(tmp_path, monkeypatch):
    pytest.importorskip("tensorflow")
    from src.pilot.data import dataset_counts, read_histories

    monkeypatch.setitem(mc.ITEM_TEXT_FORMATS, "toy", lambda m: m["title"])
    reviews, meta = _toy_raw(tmp_path)
    out = tmp_path / "beauty"
    with pytest.raises(ValueError, match="counts differ"):
        mc.build(reviews, meta, str(out), "toy", expected={"users": 6, "items": 5, "interactions": 25})
    assert not out.exists()  # nothing written when the acceptance check fails
    with pytest.raises(ValueError, match="unknown item text format"):
        mc.build(reviews, meta, str(out), "nope", expected=None)
    res = mc.build(reviews, meta, str(out), "toy",
                   expected={"users": 5, "items": 5, "interactions": 25}, rows_per_shard=3)
    assert res["counts"] == {"users": 5, "items": 5, "interactions": 25}
    assert res["kcore_filter_was_noop"] is True
    assert res["split_interactions"] == {"training": 15, "evaluation": 20, "testing": 25}
    counts = dataset_counts(str(out))
    assert counts["testing"]["rows"] == 5 and counts["testing"]["interactions"] == 25
    assert counts["training"]["min_len"] == 3 and counts["evaluation"]["min_len"] == 4
    uids, test_h = read_histories(str(out / "testing"))
    _, train_h = read_histories(str(out / "training"))
    assert list(uids) == [0, 1, 2, 3, 4]
    for full, tr in zip(test_h, train_h):
        assert list(tr) == list(full[:-2])
    maps = json.loads((out / "datamaps.json").read_text())
    assert sorted(maps["item2id"].values()) == [0, 1, 2, 3, 4]
    # items/: id + text, aligned with datamaps
    import tensorflow as tf

    shards = sorted(str(p) for p in (out / "items").glob("*.tfrecord.gz"))
    desc = {"id": tf.io.FixedLenFeature([1], tf.int64), "text": tf.io.FixedLenFeature([1], tf.string)}
    got = {}
    for rec in tf.data.TFRecordDataset(shards, compression_type="GZIP"):
        ex = tf.io.parse_single_example(rec, desc)
        got[int(ex["id"][0])] = ex["text"][0].numpy().decode()
    assert got == {iid: f"title {asin}" for asin, iid in maps["item2id"].items()}


def test_grid_item_text_format_and_missing_fields():
    full = {"asin": "A", "title": "OPI Nail Lacquer", "brand": "OPI", "price": 12.0,
            "categories": [["Beauty", "Makeup", "Nails"], ["Other"]]}
    assert mc.item_text(full, "grid") == ("Title: OPI Nail Lacquer; Brand: OPI; "
                                          "Categories: ['Beauty', 'Makeup', 'Nails']; Price: 12.0; ")
    bare = {"asin": "B", "categories": [["Beauty", "Fragrance", "Women's"]]}
    assert mc.item_text(bare, "grid") == ("Title: nan; Brand: Unknown; "
                                          "Categories: ['Beauty', 'Fragrance', \"Women's\"]; Price: nan; ")
    assert mc.item_text({"brand": "", "price": 3.04}, "grid") == (
        "Title: nan; Brand: ; Categories: []; Price: 3.04; ")
