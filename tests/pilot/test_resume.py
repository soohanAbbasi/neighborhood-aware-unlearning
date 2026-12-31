"""Unit tests for the resume logic of 00_prepare (src/pilot/prepare.py, beauty_data digests)."""

import ast
import json
import os
import tarfile

import pytest
import torch

from src.pilot import beauty_data as bd
from src.pilot import prepare as P

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _previous_output(root, files=P.RESUME_FILES):
    d = root / "sidsec-00-prepare" / "prepared"
    d.mkdir(parents=True)
    for f in files:
        (d / f).write_bytes(b"x")
    return d


# ---------------------------------------------------------------------------
# Finding the previous output
# ---------------------------------------------------------------------------


def test_find_previous_output_none(tmp_path):
    assert P.find_previous_output(str(tmp_path)) is None
    assert P.find_previous_output(str(tmp_path / "missing")) is None


def test_find_previous_output_nested(tmp_path):
    d = _previous_output(tmp_path)
    assert P.find_previous_output(str(tmp_path)) == str(d)


def test_find_previous_output_missing_file(tmp_path):
    _previous_output(tmp_path, files=("beauty_sid.pt", "beauty_emb.pt"))
    with pytest.raises(RuntimeError, match="lacks .*sid_codebook.ckpt"):
        P.find_previous_output(str(tmp_path))


def test_find_previous_output_several(tmp_path):
    _previous_output(tmp_path / "a")
    _previous_output(tmp_path / "b")
    with pytest.raises(RuntimeError, match="several previous outputs"):
        P.find_previous_output(str(tmp_path))


# ---------------------------------------------------------------------------
# Verifying embeddings and the SID table
# ---------------------------------------------------------------------------


def test_embeddings_report(tmp_path):
    good = tmp_path / "e.pt"
    torch.save({"embeddings": torch.zeros(3, 4), "item_ids": torch.arange(3)}, good)
    assert P.embeddings_report(str(good), 3, dim=4)["errors"] == []
    bad = tmp_path / "b.pt"
    E = torch.zeros(3, 4)
    E[0, 0] = float("nan")
    torch.save({"embeddings": E, "item_ids": torch.tensor([0, 2, 1])}, bad)
    errors = P.embeddings_report(str(bad), 4, dim=4)["errors"]
    assert len(errors) == 3  # shape, id order, non-finite


def test_sid_expectation_errors():
    report = {"shape": [4, 3], "unique_ids": 3, "max_dedup_digit": 1}
    assert P.sid_expectation_errors(report, {"shape": [4, 3], "unique_ids": 3}) == []
    assert P.sid_expectation_errors(report, {"max_dedup_digit": 19, "unique_code_prefixes": 2}) == [
        "max_dedup_digit: 1, expected 19", "unique_code_prefixes: None, expected 2"]


def test_expected_sid_in_notebook_matches_report_keys(tmp_path):
    """EXPECTED_SID in the notebook only uses keys that sid_table_report produces."""
    src = open(os.path.join(REPO, "notebooks", "00_prepare.py")).read()
    expected = next(ast.literal_eval(n.value) for n in ast.walk(ast.parse(src))
                    if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "EXPECTED_SID")
    t = torch.tensor([[0, 0, 1], [3, 3, 0], [7, 7, 2], [0, 1, 0]])
    torch.save(t, tmp_path / "s.pt")
    report = P.sid_table_report(str(tmp_path / "s.pt"), 3)
    assert set(expected) <= set(report)
    assert expected["shape"] == [4, 12101] and expected["unique_ids"] == 12101


def test_sid_tables_equal(tmp_path):
    a = torch.tensor([[1, 2], [3, 4]])
    torch.save(a, tmp_path / "a.pt")
    torch.save(a.clone(), tmp_path / "b.pt")
    torch.save(torch.tensor([[1, 2], [3, 5]]), tmp_path / "c.pt")
    torch.save(torch.tensor([[1, 2, 0], [3, 4, 0]]), tmp_path / "d.pt")
    assert P.sid_tables_equal(str(tmp_path / "a.pt"), str(tmp_path / "b.pt"))
    assert not P.sid_tables_equal(str(tmp_path / "a.pt"), str(tmp_path / "c.pt"))
    assert not P.sid_tables_equal(str(tmp_path / "a.pt"), str(tmp_path / "d.pt"))


# ---------------------------------------------------------------------------
# Rebuild vs previous build report
# ---------------------------------------------------------------------------


def _report(**kw):
    r = {"counts": {"users": 2, "items": 3, "interactions": 10},
         "split_interactions": {"training": 6, "evaluation": 8, "testing": 10},
         "example_item_text": "Title: a; ",
         "files": [{"file": "r.gz", "url": "u", "size_bytes": 5, "sha256": "aa"}]}
    r.update(kw)
    return r


def test_compare_build_reports_match_and_old_report_without_digests():
    current = _report(content_sha256={"training": "t"}, split_rows={"training": 2})
    errors, compared = P.compare_build_reports(_report(), current)
    assert errors == []
    assert compared == ["counts", "split_interactions", "example_item_text", "files"]


def test_compare_build_reports_mismatches():
    prev = _report(content_sha256={"training": "t"})
    cur = _report(counts={"users": 2, "items": 4, "interactions": 10}, content_sha256={"training": "x"},
                  files=[{"file": "r.gz", "url": "u", "size_bytes": 5, "sha256": "bb"}])
    errors, _ = P.compare_build_reports(prev, cur)
    text = " | ".join(errors)
    assert "counts:" in text and "content_sha256:" in text and "raw files:" in text


def test_compare_build_reports_requires_counts_and_files():
    errors, _ = P.compare_build_reports({"example_item_text": "Title: a; "}, _report())
    assert "previous report has no counts" in errors
    assert "previous report has no raw-file records" in errors


def test_content_digest_depends_on_records_not_gzip_bytes(tmp_path):
    rows = [(0, [1, 2]), (1, [3])]
    bd.write_split(str(tmp_path / "a"), rows, 1)
    bd.write_split(str(tmp_path / "b"), rows, 1)
    bd.write_split(str(tmp_path / "c"), [(0, [1, 2]), (1, [4])], 1)
    da = bd.content_digest(str(tmp_path / "a"))
    assert da == bd.content_digest(str(tmp_path / "b"))
    assert da != bd.content_digest(str(tmp_path / "c"))
    bd.write_split(str(tmp_path / "d"), rows, 2)  # same records, other shard layout
    assert da != bd.content_digest(str(tmp_path / "d"))


# ---------------------------------------------------------------------------
# Single-file snapshots
# ---------------------------------------------------------------------------


def test_tar_dir_round_trip_and_replace(tmp_path):
    src = tmp_path / "beauty"
    (src / "items").mkdir(parents=True)
    (src / "items" / "data_0.tfrecord.gz").write_bytes(b"abc")
    tar_path = str(tmp_path / "beauty.tar")
    P.tar_dir(str(src), tar_path)
    (src / "datamaps.json").write_text("{}")
    P.tar_dir(str(src), tar_path)  # refreshed after a later step
    assert not os.path.exists(tar_path + ".part")
    with tarfile.open(tar_path) as tar:
        assert sorted(tar.getnames()) == ["beauty", "beauty/datamaps.json", "beauty/items",
                                          "beauty/items/data_0.tfrecord.gz"]
        assert tar.extractfile("beauty/items/data_0.tfrecord.gz").read() == b"abc"


# ---------------------------------------------------------------------------
# Notebook: semantic IDs are never recomputed when a previous output is reused
# ---------------------------------------------------------------------------


def _calls_under_if(tree, func_names):
    """For each call to P.<func> in ``tree``: the source of the enclosing ``if`` tests."""
    found = {}

    def visit(node, tests):
        if isinstance(node, ast.If):
            for child in node.body:
                visit(child, tests + [ast.unparse(node.test)])
            for child in node.orelse:
                visit(child, tests + ["else of " + ast.unparse(node.test)])
            return
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and node.func.attr in func_names:
            found.setdefault(node.func.attr, []).append(tests)
        for child in ast.iter_child_nodes(node):
            visit(child, tests)

    visit(tree, [])
    return found


def test_notebook_skips_embedding_and_sid_training_when_resuming():
    src = open(os.path.join(REPO, "notebooks", "00_prepare.py")).read()
    found = _calls_under_if(ast.parse(src), {"embed_commands", "sid_train_command",
                                             "find_previous_output", "compare_build_reports"})
    assert found["embed_commands"] == [["not PREV"]]
    assert found["sid_train_command"] == [["not PREV"]]
    assert found["compare_build_reports"] == [["PREV"]]
    assert "RESUME = True" in src
