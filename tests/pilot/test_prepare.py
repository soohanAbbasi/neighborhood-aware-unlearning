"""Unit tests for src/pilot/prepare.py and src/pilot/notebook.py on toy data."""

import ast
import json
import os
import sys

import pytest

from src.pilot import beauty_data as bd
from src.pilot import notebook as nbconv
from src.pilot import prepare as P

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ---------------------------------------------------------------------------
# Clock and subprocess runner
# ---------------------------------------------------------------------------


def test_session_clock():
    clock = P.SessionClock(1.0, start=0.0)
    assert clock.elapsed_h(now=1800.0) == 0.5
    assert clock.check("step", now=1800.0) == 0.5
    with pytest.raises(RuntimeError, match="session limit 1.0 h reached"):
        clock.check("training", now=3600.0)


def test_run_streams_to_log(tmp_path, capsys):
    log = tmp_path / "logs" / "ok.log"
    P.run([sys.executable, "-c", "print('hello'); print('world')"], str(log))
    assert "hello" in capsys.readouterr().out
    text = log.read_text()
    assert text.startswith("$ ") and "hello\nworld\n" in text


def test_run_raises_with_tail(tmp_path):
    log = tmp_path / "bad.log"
    code = "import sys\nfor i in range(50): print('line', i)\nsys.exit(3)"
    with pytest.raises(RuntimeError) as e:
        P.run([sys.executable, "-c", code], str(log), tail=5)
    msg = str(e.value)
    assert "exit code 3" in msg and "line 49" in msg and "line 44" not in msg


# ---------------------------------------------------------------------------
# Pipeline commands
# ---------------------------------------------------------------------------


def test_embed_commands_match_embed_items_sh_plus_single_gpu():
    infer, merge = P.embed_commands("D", "R", "out.pt")
    assert infer[1:3] == ["-m", "src.inference"]
    assert "experiment=sem_embeds_inference_flat" in infer and "data_dir=D" in infer
    assert "hydra.run.dir=R" in infer and "trainer.devices=1" in infer
    assert "callbacks.pickle_writer.should_merge_files_on_main=false" in infer
    assert merge[1:] == ["-m", "scripts.merge_predictions", "embeddings", os.path.join("R", "pickle"), "out.pt"]


def test_sid_commands_single_gpu_fp32_default_seed():
    train = P.sid_train_command("D", "e.pt", "R")
    for o in ["experiment=rkmeans_train_flat", "embedding_path='e.pt'", "embedding_dim=2048",
              "num_hierarchies=3", "codebook_width=256", "trainer.devices=1",
              "trainer.precision=32", "trainer.strategy=auto", "trainer.sync_batchnorm=false",
              "callbacks.model_checkpoint.dirpath=R/train/checkpoints"]:
        assert o in train, o
    assert not any(a.startswith("seed=") for a in train)  # RQ-KMeans keeps the config seed (42)
    infer, merge = P.sid_infer_commands("D", "e.pt", "R", "c.ckpt", "sid.pt")
    assert "experiment=rkmeans_inference_flat" in infer and "ckpt_path='c.ckpt'" in infer
    assert "trainer.devices=1" in infer and "trainer.precision=32" in infer
    assert merge[-3:] == ["sids", os.path.join("R", "infer", "pickle"), "sid.pt"]


def test_sid_configs_default_seed_is_42():
    import yaml

    for name in ["rkmeans_train_flat", "rkmeans_inference_flat"]:
        with open(os.path.join(REPO, "configs", "experiment", f"{name}.yaml")) as f:
            assert yaml.safe_load(f)["seed"] == 42


def test_poison_command():
    assert P.poison_command("C", "O", "unpopular", 2) == [
        "bash", "scripts/pipeline/poison.sh", "C", "O", "unpopular", "2"]


def test_latest_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError):
        P.latest_checkpoint(str(tmp_path))
    a, b = tmp_path / "a.ckpt", tmp_path / "b.ckpt"
    a.write_text("a"); b.write_text("b")
    os.utime(a, (1, 1)); os.utime(b, (2, 2))
    assert P.latest_checkpoint(str(tmp_path)) == str(b)


# ---------------------------------------------------------------------------
# Semantic-ID table
# ---------------------------------------------------------------------------


def _save(t, path):
    import torch

    torch.save(t, path)
    return str(path)


def test_sid_table_report_ok(tmp_path):
    import torch

    t = torch.tensor([[0, 0, 1, 255], [3, 3, 0, 1], [7, 7, 2, 0], [0, 1, 0, 0]])
    r = P.sid_table_report(_save(t, tmp_path / "s.pt"), n_items=4, width=256)
    assert r["errors"] == [] and r["shape"] == [4, 4]
    assert r["unique_ids"] == 4 and r["unique_code_prefixes"] == 3 and r["max_dedup_digit"] == 1


def test_sid_table_report_errors(tmp_path):
    import torch

    wrong_shape = P.sid_table_report(_save(torch.zeros(3, 4, dtype=torch.long), tmp_path / "a.pt"), 4)
    assert "shape [3, 4], expected [4, 4]" in wrong_shape["errors"][0]
    t = torch.tensor([[0, 0, 300], [1, 1, 0], [2, 2, 0], [0, 0, 0]])
    r = P.sid_table_report(_save(t, tmp_path / "b.pt"), n_items=3, width=256)
    assert any("outside [0, 256)" in e for e in r["errors"])
    assert any("1 duplicate semantic IDs" in e for e in r["errors"])


# ---------------------------------------------------------------------------
# Labels and cross-checks
# ---------------------------------------------------------------------------


def _toy_poisoned(tmp_path, n_clean=99, ratio=0.01, mutate=None):
    """Clean dir with n_clean users, poisoned dir with the bandwagon layout."""
    clean, pois = tmp_path / "clean", tmp_path / "pois"
    seqs = {u: [u % 7, (u + 1) % 7, (u + 2) % 7, (u + 3) % 7, (u + 4) % 7] for u in range(n_clean)}
    n_spam = P.expected_n_spam(ratio, n_clean)
    spam = list(range(n_clean, n_clean + n_spam))
    for d in (clean, pois):
        for split, cut in (("training", slice(None, -2)), ("evaluation", slice(None, -1)),
                           ("testing", slice(None))):
            bd.write_split(str(d / split), [(u, s[cut]) for u, s in seqs.items()], 40)
    bd.write_split(str(tmp_path / "spam_tmp"), [(u, [6, 6, 3]) for u in spam], 40)
    for i, name in enumerate(sorted(os.listdir(tmp_path / "spam_tmp"))):
        os.replace(tmp_path / "spam_tmp" / name, pois / "training" / f"data_spam_{i}.tfrecord.gz")
    manifest = {"spam_user_ids": spam, "n_spam_users": n_spam, "max_clean_user_id": n_clean - 1,
                "poisoning_ratio": ratio}
    if mutate:
        mutate(manifest, clean, pois, seqs, spam)
    return str(clean), str(pois), manifest


def test_expected_n_spam_matches_bandwagon_formula():
    assert P.expected_n_spam(0.01, 22363) == 226
    assert P.expected_n_spam(0.01, 99) == 1


def test_labels_and_checks_ok(tmp_path):
    clean, pois, manifest = _toy_poisoned(tmp_path)
    labels, errors = P.labels_and_checks(clean, pois, manifest)
    assert errors == []
    assert len(labels) == 100 and labels[-1] == (99, 1) and sum(f for _, f in labels) == 1
    assert labels[:2] == [(0, 0), (1, 0)]
    path = tmp_path / "labels.csv"
    P.write_labels_csv(labels, str(path))
    lines = path.read_text().splitlines()
    assert lines[0] == "user_id,is_fake" and lines[1] == "0,0" and lines[-1] == "99,1"


def test_labels_and_checks_detects_manifest_mismatch(tmp_path):
    def bad(manifest, *_):
        manifest["spam_user_ids"] = [5]  # a real user
        manifest["n_spam_users"] = 2

    clean, pois, manifest = _toy_poisoned(tmp_path, mutate=bad)
    _, errors = P.labels_and_checks(clean, pois, manifest)
    text = " | ".join(errors)
    assert "!= manifest spam_user_ids" in text
    assert "wrong shard type" in text and "n_spam_users 2" in text
    assert "not contiguous" in text


def test_labels_and_checks_detects_leak_and_changed_rows(tmp_path):
    def bad(manifest, clean, pois, seqs, spam):
        rows = [(u, s) for u, s in seqs.items()] + [(spam[0], [1, 2, 3])]
        bd.write_split(str(pois / "testing_new"), rows, 1000)
        for name in os.listdir(pois / "testing"):
            os.remove(pois / "testing" / name)
        os.replace(pois / "testing_new" / "partition_0.tfrecord.gz", pois / "testing" / "partition_0.tfrecord.gz")
        changed = [(u, s[:-2] if u else [0, 0, 0]) for u, s in seqs.items()]
        for name in os.listdir(pois / "training"):
            if name.startswith("partition_"):
                os.remove(pois / "training" / name)
        bd.write_split(str(pois / "training"), changed, 40)

    clean, pois, manifest = _toy_poisoned(tmp_path, mutate=bad)
    _, errors = P.labels_and_checks(clean, pois, manifest)
    text = " | ".join(errors)
    assert "1 fake users appear in testing/" in text
    assert "1 real users have a changed training sequence" in text


def test_read_split_rejects_duplicate_users(tmp_path):
    bd.write_split(str(tmp_path / "s"), [(1, [1]), (1, [2])], 10)
    with pytest.raises(ValueError, match="appears twice"):
        P.read_split(str(tmp_path / "s"))


# ---------------------------------------------------------------------------
# Provenance and summary
# ---------------------------------------------------------------------------


def test_file_hashes_and_versions(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.txt").write_bytes(b"abc")
    (tmp_path / "versions.txt").write_text("old")
    hashes = P.file_hashes(str(tmp_path), exclude=["versions.txt"])
    assert hashes == [(os.path.join("sub", "a.txt"), 3,
                       "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")]
    P.write_versions(str(tmp_path / "versions.txt"), {"git commit": "abc123"}, "pkg==1.0\n", hashes)
    text = (tmp_path / "versions.txt").read_text()
    assert text.startswith("# git commit: abc123\n")
    assert "## pip freeze\npkg==1.0\n" in text and "sub/a.txt\t3\tba7816bf" in text


def test_summary_block():
    out = P.summary_block({"tests": {"pass": True, "detail": "20 passed"},
                           "counts": {"pass": False, "detail": "users 1"}})
    assert "PASS  tests" in out and "FAIL  counts" in out and "OVERALL: FAIL" in out
    assert "OVERALL: PASS" in P.summary_block({"a": {"pass": True}})


# ---------------------------------------------------------------------------
# Notebook conversion
# ---------------------------------------------------------------------------


def test_percent_to_notebook():
    text = "# header dropped\n\n# %% [markdown]\n# # Title\n#\n# text\n\n# %%\nx = 1\n\ny = 2\n\n# %%\nprint(x)\n"
    nb = nbconv.percent_to_notebook(text)
    assert [c["cell_type"] for c in nb["cells"]] == ["markdown", "code", "code"]
    assert nb["cells"][0]["source"] == ["# Title\n", "\n", "text"]
    assert nb["cells"][1]["source"] == ["x = 1\n", "\n", "y = 2"]
    assert nb["nbformat"] == 4 and nb["cells"][1]["outputs"] == []


def test_prepare_notebook_in_sync_and_valid():
    py = os.path.join(REPO, "notebooks", "00_prepare.py")
    ipynb = os.path.join(REPO, "notebooks", "00_prepare.ipynb")
    with open(py, encoding="utf-8") as f:
        text = f.read()
    ast.parse(text)
    with open(ipynb, encoding="utf-8") as f:
        assert json.load(f) == nbconv.percent_to_notebook(text), \
            "regenerate: python -m src.pilot.notebook notebooks/00_prepare.py notebooks/00_prepare.ipynb"
    for line in ['BRANCH = "fresh-start"', 'ACCELERATOR = "gpu"', "SESSION_LIMIT_H = 9.0", "SEED = 2",
                 'POISON_STRATEGY = "unpopular"', "REPO_URL = "]:
        assert line in text
