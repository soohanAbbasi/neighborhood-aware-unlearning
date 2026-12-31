# 00_prepare: clean Beauty data, flan-t5-xl item embeddings, RQ-KMeans semantic IDs and the
# poisoned training data, for the TIGER poisoning-detection pilot.
# Percent-format script; notebooks/00_prepare.ipynb is generated from it with
#   python -m src.pilot.notebook notebooks/00_prepare.py notebooks/00_prepare.ipynb

# %% [markdown]
# # 00_prepare: data, embeddings, semantic IDs, poisoned data
#
# Kaggle settings:
# - `ACCELERATOR = "gpu"` (default): **Accelerator: GPU T4 x2** (only one GPU is used), **Internet: on**.
# - `ACCELERATOR = "cpu"`: **Accelerator: None**, **Internet: on**. Embeddings and RQ-KMeans run
#   on CPU in fp32 with the repo's batch sizes; progress lines show items/min and the ETA.
#   Outputs have the same format and location as in gpu mode.
#
# Resume: if a previous 00_prepare output is attached as input (Add Input -> Your Work ->
# the earlier version of this notebook), its `beauty_sid.pt` and `beauty_emb.pt` are verified
# and reused, and the embedding and RQ-KMeans steps are skipped. Semantic IDs are never
# recomputed when a verified SID table exists.
#
# `prepared/beauty.tar`, `prepared/logs.tar` and `prepared/beauty_spam_unpopular.tar` are
# single-file copies of those folders, refreshed after every step.
#
# Run all cells in order. Every step stops the notebook with an error if a check fails.
# Outputs go to `/kaggle/working/prepared/`; the last cell prints a SUMMARY block.

# %%
# Parameters
REPO_URL = "https://github.com/soohanAbbasi/neighborhood-aware-unlearning"
BRANCH = "fresh-start"
SESSION_LIMIT_H = 9.0
ACCELERATOR = "gpu"       # "gpu" (Tesla T4) or "cpu"

SEED = 2                  # data and poisoning seed (RQ-KMeans keeps the repo default 42)
POISON_STRATEGY = "unpopular"
WORK = "/tmp/sidsec"      # repo clone, downloads and run dirs (not saved as notebook output)
OUT = "/kaggle/working/prepared"

RESUME = True             # reuse a verified previous output attached under /kaggle/input
# The SID table built by Version 3 (Kaggle CPU, commit 3289784); a reused table must match.
EXPECTED_SID = {"shape": [4, 12101], "unique_ids": 12101, "unique_code_prefixes": 10665,
                "max_dedup_digit": 19, "codes_used_per_level": [256, 256, 256]}

# %%
# Environment check: in gpu mode fail early unless the GPU is a Tesla T4.
import os, platform, subprocess, sys, time

START = time.time()
if ACCELERATOR not in ("gpu", "cpu"):
    raise ValueError(f"ACCELERATOR must be 'gpu' or 'cpu', got {ACCELERATOR!r}")
import torch

name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
cap = torch.cuda.get_device_capability(0) if name else None
arch = torch.cuda.get_arch_list() if torch.cuda.is_available() else []
print("Python      ", platform.python_version())
print("torch       ", torch.__version__, "| CUDA", torch.version.cuda)
print("GPUs        ", torch.cuda.device_count(), "| GPU 0:", name, "| capability", cap)
print("arch list   ", arch)
print("CPU cores   ", os.cpu_count(), "| torch threads", torch.get_num_threads(),
      "| RAM GB", round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1))
TORCH_VERSION = torch.__version__
problems = []
if ACCELERATOR == "cpu":
    print("ACCELERATOR = 'cpu': T4 check skipped; embeddings and RQ-KMeans run on CPU (fp32)")
elif not name:
    problems.append("no CUDA GPU visible: set Accelerator to 'GPU T4 x2' in the notebook settings")
else:
    if "T4" not in name:
        problems.append(f"GPU is {name!r}, expected a Tesla T4: set Accelerator to 'GPU T4 x2'")
    if cap != (7, 5):
        problems.append(f"compute capability {cap}, expected (7, 5) for a T4")
    if "sm_75" not in arch:
        problems.append(f"this torch build has no sm_75 (T4) kernels: {arch}")
if problems:
    raise RuntimeError("STOP: " + "; ".join(problems))
if ACCELERATOR == "gpu":
    print("GPU check: PASS")

# %%
# Clone the repo (branch fresh-start) and start from an empty output directory.
import shutil

REPO = os.path.join(WORK, "repo")
shutil.rmtree(WORK, ignore_errors=True)
shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(WORK)
os.makedirs(os.path.join(OUT, "logs"))
subprocess.run(["git", "clone", "--branch", BRANCH, "--depth", "1", REPO_URL, REPO], check=True)
os.chdir(REPO)
sys.path.insert(0, REPO)
GIT_COMMIT = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                            check=True).stdout.strip()
print("commit", GIT_COMMIT)

# %%
# Minimal pinned install. Kaggle's torch is kept; the pins are the repo's requirements.txt
# versions of the packages the pipeline imports and Kaggle may lack or ship in another version.
PINS = ["hydra-core==1.3.2", "hydra-colorlog==1.2.0", "omegaconf==2.3.0", "rootutils==1.0.7",
        "lightning==2.5.0", "torchmetrics==1.0.3", "transformers==4.47.0", "tokenizers==0.21.0",
        "python-dotenv==1.0.1"]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PINS], check=True)
# Other modules the pipeline imports: Kaggle normally ships them; install only if missing.
NEEDED = {"google.cloud.bigquery": "google-cloud-bigquery==3.29.0",  # src/utils/inference_utils.py
          "psutil": "psutil==6.1.1", "pyarrow": "pyarrow==20.0.0", "pandas": "pandas==2.3.0",
          "scipy": "scipy==1.15.3", "fsspec": "fsspec==2024.9.0", "rich": "rich==13.7.1",
          "tensorflow": "tensorflow-cpu==2.18.0", "yaml": "pyyaml==6.0.2", "pytest": "pytest==8.3.2"}
missing = [spec for mod, spec in NEEDED.items()
           if subprocess.run([sys.executable, "-c", f"import {mod}"], capture_output=True).returncode]
if missing:
    print("installing missing:", missing)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
after = subprocess.run([sys.executable, "-c", "import torch; print(torch.__version__)"],
                       capture_output=True, text=True, check=True).stdout.strip()
if after != TORCH_VERSION:
    raise RuntimeError(f"STOP: pip changed torch from {TORCH_VERSION} to {after}")
subprocess.run([sys.executable, "-c", "import hydra, lightning, transformers, tensorflow, rootutils, "
                "psutil, pyarrow, google.cloud.bigquery; "
                "print('imports OK: lightning', lightning.__version__, '| transformers', "
                "transformers.__version__, '| tensorflow', tensorflow.__version__)"], check=True)

# %%
# Pilot unit tests: stop if any fails.
from contextlib import contextmanager

from src.pilot import prepare as P

clock = P.SessionClock(SESSION_LIMIT_H, start=START)
ACC = P.accelerator_overrides(ACCELERATOR)  # [] for gpu, ["trainer.accelerator=cpu"] for cpu
LOGS = os.path.join(OUT, "logs")
POISONED = os.path.join(OUT, f"beauty_spam_{POISON_STRATEGY}")


def snapshot():
    """Single-file .tar copies of the output folders (kept even if a later step fails)."""
    for d in ("beauty", os.path.basename(POISONED), "logs"):
        src = os.path.join(OUT, d)
        if os.path.isdir(src) and os.listdir(src):
            P.tar_dir(src, src + ".tar")


@contextmanager
def step(name):
    """Session-limit check before a step; snapshot after it, also when it fails."""
    try:
        clock.check(name)
        yield
    finally:
        snapshot()


res = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/pilot"],
                     capture_output=True, text=True)
print(res.stdout[-3000:], res.stderr[-2000:])
with open(os.path.join(LOGS, "pytest.log"), "w") as f:
    f.write(res.stdout + res.stderr)
snapshot()
TESTS = res.stdout.strip().splitlines()[-1] if res.stdout.strip() else "no output"
if res.returncode != 0:
    raise RuntimeError(f"STOP: pilot unit tests failed: {TESTS}")
print("unit tests: PASS |", TESTS)

# %%
# Previous output attached as input? (see the markdown cell at the top)
PREV = P.find_previous_output() if RESUME else None
print("previous output:", PREV or "none (embeddings and semantic IDs will be computed)")
if PREV:
    for f in P.RESUME_FILES:
        path = os.path.join(PREV, f)
        print(f"  {f:20s} {os.path.getsize(path):>12d} bytes  sha256 {P.sha256_file(path)}")

# %%
# Clean Beauty dataset from the McAuley Lab files (download, sha256 check, counts check),
# written directly to prepared/beauty. When resuming, the rebuild must match the previous
# build report.
import json

BEAUTY = os.path.join(OUT, "beauty")
with step("data build"):
    P.run([sys.executable, "-m", "src.pilot.beauty_data", BEAUTY, "--raw-dir", os.path.join(WORK, "raw"),
           "--download", "--report", os.path.join(OUT, "beauty_report.json")],
          os.path.join(LOGS, "beauty_data.log"))
    REPORT = json.load(open(os.path.join(OUT, "beauty_report.json")))
    COUNTS = REPORT["counts"]
    print("counts", COUNTS, "| split interactions", REPORT["split_interactions"])
    if PREV:
        PREV_REPORT = json.load(open(os.path.join(PREV, "beauty_report.json")))
        REBUILD_ERRORS, COMPARED = P.compare_build_reports(PREV_REPORT, REPORT)
        print("rebuild vs previous report, compared:", COMPARED)
        if REBUILD_ERRORS:
            raise RuntimeError("STOP: rebuild differs from the previous build: " + "; ".join(REBUILD_ERRORS))
        print("rebuild matches the previous build report: PASS")

# %%
# Resume: verify and reuse the previous embeddings and SID table (skips the next two cells).
# Checks: embeddings shape/ids/finite; SID table checks plus EXPECTED_SID; and the attached
# codebook, applied to the attached embeddings on CPU, must give exactly the attached table
# (a consistency check only: its result is discarded, the attached table is used).
EMB = os.path.join(OUT, "beauty_emb.pt")
SID = os.path.join(OUT, "beauty_sid.pt")
if PREV:
    with step("verify previous embeddings and SIDs"):
        prev_emb, prev_sid = os.path.join(PREV, "beauty_emb.pt"), os.path.join(PREV, "beauty_sid.pt")
        prev_ckpt = os.path.join(PREV, "sid_codebook.ckpt")
        EMB_REPORT = P.embeddings_report(prev_emb, COUNTS["items"])
        SID_REPORT = P.sid_table_report(prev_sid, COUNTS["items"])
        print("embeddings", EMB_REPORT)
        print("SID table ", SID_REPORT)
        errors = EMB_REPORT["errors"] + SID_REPORT["errors"] + P.sid_expectation_errors(SID_REPORT, EXPECTED_SID)
        if errors:
            raise RuntimeError("STOP: previous output failed verification: " + "; ".join(errors))
        check_pt = os.path.join(WORK, "sid_check.pt")
        for cmd in P.sid_infer_commands(BEAUTY, prev_emb, os.path.join(WORK, "runs", "sid_check"), prev_ckpt,
                                        check_pt, extra=P.accelerator_overrides("cpu")
                                        + P.progress_overrides(COUNTS["items"], every_n_batches=20)):
            P.run(cmd, os.path.join(LOGS, "sid_check.log"))
        if not P.sid_tables_equal(check_pt, prev_sid):
            raise RuntimeError("STOP: the attached codebook and embeddings do not reproduce the attached SID table")
        print("codebook + embeddings reproduce the attached SID table: PASS")
        for f in ("beauty_emb.pt", "beauty_sid.pt", "sid_codebook.ckpt"):
            shutil.copy2(os.path.join(PREV, f), os.path.join(OUT, f))
        SID_SOURCE = f"reused from {PREV} (verified)"
        print("reused previous embeddings and SID table")

# %%
# Item embeddings with flan-t5-xl (fp32, one GPU or CPU): same commands as embed_items.sh.
# Progress lines: items done, items/min, ETA. Skipped when resuming.
if not PREV:
    with step("embeddings"):
        EMBED_EXTRA = ACC + P.progress_overrides(COUNTS["items"],
                                                 every_n_batches=50 if ACCELERATOR == "gpu" else 25)
        for cmd in P.embed_commands(BEAUTY, os.path.join(WORK, "runs", "embed"), EMB, extra=EMBED_EXTRA):
            P.run(cmd, os.path.join(LOGS, "embed.log"))
        EMB_REPORT = P.embeddings_report(EMB, COUNTS["items"])
        print("embeddings", EMB_REPORT)
        if EMB_REPORT["errors"]:
            raise RuntimeError("STOP: embeddings: " + "; ".join(EMB_REPORT["errors"]))

# %%
# RQ-KMeans semantic IDs (3 x 256 + de-duplication digit; precision 32, seed 42, one GPU
# or CPU): same commands as train_sid.sh. Skipped when resuming.
if not PREV:
    with step("semantic IDs"):
        SID_RUN = os.path.join(WORK, "runs", "sid")
        P.run(P.sid_train_command(BEAUTY, EMB, SID_RUN, extra=ACC), os.path.join(LOGS, "sid_train.log"))
        CKPT = P.latest_checkpoint(os.path.join(SID_RUN, "train", "checkpoints"))
        SID_EXTRA = ACC + P.progress_overrides(COUNTS["items"], every_n_batches=20)
        for cmd in P.sid_infer_commands(BEAUTY, EMB, SID_RUN, CKPT, SID, extra=SID_EXTRA):
            P.run(cmd, os.path.join(LOGS, "sid_infer.log"))
        shutil.copy2(CKPT, os.path.join(OUT, "sid_codebook.ckpt"))
        SID_REPORT = P.sid_table_report(SID, COUNTS["items"])
        print("SID table", SID_REPORT)
        if SID_REPORT["errors"]:
            raise RuntimeError("STOP: semantic-ID table: " + "; ".join(SID_REPORT["errors"]))
        SID_SOURCE = f"computed in this run ({ACCELERATOR})"
SID_SHA256 = P.sha256_file(SID)
print("SID table sha256", SID_SHA256, "|", SID_SOURCE)

# %%
# Poisoned training data: the repo's poison.sh (bandwagon, 1%, target strategy unpopular,
# seed 2), then labels.csv from forget_manifest.json, cross-checked against the data.
with step("poisoning"):
    P.run(P.poison_command(BEAUTY, POISONED, POISON_STRATEGY, SEED), os.path.join(LOGS, "poison.log"))
    MANIFEST = json.load(open(os.path.join(POISONED, "forget_manifest.json")))
    LABELS, LABEL_ERRORS = P.labels_and_checks(BEAUTY, POISONED, MANIFEST)
    P.write_labels_csv(LABELS, os.path.join(OUT, "labels.csv"))
    N_FAKE = sum(f for _, f in LABELS)
    print(f"labels: {len(LABELS)} training users, {N_FAKE} fake | target items {MANIFEST['target_items']} "
          f"| ratio {MANIFEST['poisoning_ratio']} | strategy {MANIFEST['target_strategy']} | seed {MANIFEST['seed']}")
    if LABEL_ERRORS:
        raise RuntimeError("STOP: labels cross-check: " + "; ".join(LABEL_ERRORS))
    print("labels cross-check: PASS")

# %%
# versions.txt (run facts, pip freeze, hash of every output file) and the SUMMARY block.
snapshot()
freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
header = {
    "git commit": f"{GIT_COMMIT} ({REPO_URL} @ {BRANCH})",
    "accelerator": ACCELERATOR,
    "GPU": f"{name} (capability {cap}), devices used: 1" if ACCELERATOR == "gpu" else "none (cpu mode)",
    "CPU cores": str(os.cpu_count()),
    "python": platform.python_version(),
    "torch": f"{TORCH_VERSION} (CUDA {torch.version.cuda})",
    "seeds": f"data/poisoning {SEED}; RQ-KMeans 42 (repo default)",
    "poisoning": f"bandwagon, ratio {MANIFEST['poisoning_ratio']}, strategy {POISON_STRATEGY}",
    "semantic IDs": f"{SID_SOURCE}; sha256 {SID_SHA256}",
    "wall clock h": f"{clock.elapsed_h():.2f}",
}
for rec in REPORT.get("files", []):
    header[f"data file {rec['file']}"] = f"{rec['url']} size_bytes {rec['size_bytes']} sha256 {rec['sha256']}"
P.write_versions(os.path.join(OUT, "versions.txt"), header, freeze,
                 P.file_hashes(OUT, exclude=["versions.txt"]))

print("output files:")
for entry in sorted(os.listdir(OUT)):
    path = os.path.join(OUT, entry)
    if os.path.isdir(path):
        n = sum(len(fs) for _, _, fs in os.walk(path))
        print(f"  {entry + '/':32s} {n} files")
    else:
        print(f"  {entry:32s} {os.path.getsize(path) / 1e6:10.2f} MB")
print(f"accelerator: {ACCELERATOR} | semantic IDs: {SID_SOURCE}")
print(P.summary_block({
    "tests": {"pass": True, "detail": TESTS},
    "counts": {"pass": COUNTS == {"users": 22363, "items": 12101, "interactions": 198502},
               "detail": f"users {COUNTS['users']} / items {COUNTS['items']} / "
                         f"interactions {COUNTS['interactions']} (expected 22363 / 12101 / 198502)"},
    "sid_shape": {"pass": SID_REPORT["shape"] == [4, 12101] and not SID_REPORT["errors"],
                  "detail": f"{SID_REPORT['shape']} (expected [4, 12101]), unique ids {SID_REPORT['unique_ids']}, "
                            f"sha256 {SID_SHA256[:12]}"},
    "fake_users": {"pass": not LABEL_ERRORS,
                   "detail": f"{N_FAKE} fake of {len(LABELS)} training users "
                             f"(expected {P.expected_n_spam(MANIFEST['poisoning_ratio'], COUNTS['users'])}); "
                             f"target items {MANIFEST['target_items']}"},
}))
print(f"outputs in {OUT}; wall clock {clock.elapsed_h():.2f} h")
