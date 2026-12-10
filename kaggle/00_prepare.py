# %% [markdown]
# # 00_prepare: data, item embeddings, semantic IDs, poisoned data (run once)
#
# Pilot: code-level poisoning detection for TIGER (see `CLAUDE.md` and `PLAN.md` in the repo).
#
# **Kaggle settings:** Accelerator = **GPU T4 x2** (only one GPU is used) with
# `ACCELERATOR = "gpu"`, or **None** (CPU) with `ACCELERATOR = "cpu"`; Internet = **on**.
# In CPU mode the T4 check is skipped and the item embeddings (flan-t5-xl) and RQ-KMeans run
# on CPU in fp32 (`trainer.accelerator=cpu`); outputs have the same format and location.
# Run with **Save Version -> Save & Run All (Commit)** so that `/kaggle/working/prepared/`
# is kept as the notebook output.
#
# Steps:
# 1. minimal pinned pip install (keeps Kaggle's torch), then `pytest tests/pilot -q`;
# 2. Beauty data: by default the official McAuley Lab 2014 files (5-core reviews + metadata),
#    preprocessed like P5 into the GRID TFRecord layout (`src/pilot/mcauley.py`); optional
#    fallback: GRID's preprocessed archive from Google Drive (gdown). Print counts;
# 3. item embeddings (flan-t5-xl, fp32) and RQ-KMeans semantic IDs (precision 32, seed 42);
# 4. 1% bandwagon poisoned training data (target strategy `unpopular`, seed 2);
# 5. save everything to `/kaggle/working/prepared/`.

# %%
# ---- Run parameters (scripts/kaggle_job.py push --set KEY=VALUE rewrites these lines) --
ACCELERATOR = "gpu"      # "gpu" (Tesla T4, one GPU) or "cpu"
DATA_SOURCE = "mcauley"  # "mcauley" (official 2014 files, P5 preprocessing) or "gdrive" (GRID archive)
ITEM_TEXT_FORMAT = None  # item text for flan-t5-xl (mcauley only): set once GRID's format is known

# %%
# ---- Parameters -----------------------------------------------------------------------
REPO_URL = "https://github.com/soohanAbbasi/neighborhood-aware-unlearning.git"
BRANCH = "claude/trusting-johnson-pk088m"

GDRIVE_FILE_ID = "1B5_q_MT3GYxmHLrMK0-lAqgpbAuikKEz"  # GRID preprocessed Amazon data (fallback)
DATASET_NAME = "beauty"
POISON_STRATEGY = "unpopular"  # poison.sh default (CLAUDE.md)
POISON_SEED = 2

REPO = "/tmp/nau"                      # clone location (not part of the notebook output)
WORK = "/tmp/prepare_work"             # intermediate files (not part of the output)
PREP = "/kaggle/working/prepared"      # notebook output -> Kaggle Dataset input for 01_train

SESSION_LIMIT_H = 9.0    # Kaggle session limit in hours: check the value shown in the Kaggle UI
SAFETY_MARGIN_H = 0.75   # plan to finish this long before the limit (saving the output takes time)
PROGRESS_EVERY_N_BATCHES = 25  # embedding / SID inference: print items/min every N batches

# %%
# ---- Environment check: GPU mode fails early unless the GPU is a T4 with sm_75 kernels -
import json, os, platform, subprocess, sys, time

assert ACCELERATOR in ("gpu", "cpu"), ACCELERATOR
assert DATA_SOURCE in ("mcauley", "gdrive"), DATA_SOURCE
if DATA_SOURCE == "mcauley" and not ITEM_TEXT_FORMAT:
    raise ValueError("DATA_SOURCE='mcauley' needs ITEM_TEXT_FORMAT (the item text written to items/); "
                     "it is not set yet. Use DATA_SOURCE='gdrive' or set ITEM_TEXT_FORMAT.")
SESSION_T0 = time.time()
SESSION_KEY = time.strftime("00_prepare_%Y%m%dT%H%M%S")
if ACCELERATOR == "gpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # single GPU, also on T4 x2 (trainer.devices=1)
else:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""   # CPU only, even if a GPU is attached

_probe = subprocess.run(
    [sys.executable, "-c",
     "import json, torch; ok = torch.cuda.is_available(); print(json.dumps({"
     "'torch': torch.__version__, 'cuda': torch.version.cuda, 'cuda_available': ok, "
     "'gpu': torch.cuda.get_device_name(0) if ok else None, "
     "'arch_list': torch.cuda.get_arch_list() if ok else []}))"],
    capture_output=True, text=True)
if _probe.returncode != 0:
    raise RuntimeError("Could not import torch:\n" + _probe.stderr)
ENV = json.loads(_probe.stdout.strip().splitlines()[-1])
print("python          :", platform.python_version())
print("torch           :", ENV["torch"], "| CUDA", ENV["cuda"])
print("GPU             :", ENV["gpu"])
print("torch arch list :", ENV["arch_list"])
print("ACCELERATOR     :", ACCELERATOR)
if ACCELERATOR == "cpu":
    _mem = subprocess.run(["free", "-g"], capture_output=True, text=True).stdout
    print("CPU cores       :", os.cpu_count())
    print(_mem)
    print("CPU mode: T4 check skipped; embeddings and RQ-KMeans run on CPU (fp32).")
elif not ENV["gpu"]:
    raise RuntimeError("No CUDA GPU visible. Settings -> Accelerator -> 'GPU T4 x2', then restart.")
if ACCELERATOR == "gpu" and "T4" not in ENV["gpu"]:
    raise RuntimeError(f"GPU is '{ENV['gpu']}', not a Tesla T4. This pilot targets T4 only "
                       "(do not use P100). Settings -> Accelerator -> 'GPU T4 x2'.")
if ACCELERATOR == "gpu" and "sm_75" not in ENV["arch_list"]:
    raise RuntimeError(f"This torch build has no sm_75 kernels ({ENV['arch_list']}); it cannot run on a T4.")
if ACCELERATOR == "gpu":
    print("OK: Tesla T4 with sm_75 kernels.")
print(f"SESSION_LIMIT_H = {SESSION_LIMIT_H} h, SAFETY_MARGIN_H = {SAFETY_MARGIN_H} h "
      f"-> work is planned to end {SESSION_LIMIT_H - SAFETY_MARGIN_H:.2f} h after the session start.")
print("REMINDER: check the session limit shown in the Kaggle UI (notebook editor, session/quota "
      "panel) and set SESSION_LIMIT_H in the first code cell if it differs.")

# %%
# ---- Clone the fork --------------------------------------------------------------------
import shutil

if os.path.isdir(REPO):
    shutil.rmtree(REPO)
subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, REPO_URL, REPO], check=True)
GIT_COMMIT = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True,
                            text=True, check=True).stdout.strip()
print("commit:", GIT_COMMIT)
os.chdir(REPO)
sys.path.insert(0, REPO)

# %% [markdown]
# ## 1. Minimal pinned install (PLAN.md §g) and unit tests
#
# Kaggle's preinstalled torch is kept (pinned through a constraints file, so pip cannot
# replace it). `transformers` must stay at 4.47.0 (beam-search cache API).

# %%
PINNED = ["lightning==2.5.0", "transformers==4.47.0", "torchmetrics==1.0.3",
          "hydra-core==1.3.2", "hydra-colorlog==1.2.0", "rootutils", "rich", "gdown", "pytest"]
# Imported by the code paths we use; installed only if missing from the Kaggle image.
NEEDED_IMPORTS = {"tensorflow": "tensorflow-cpu==2.18.0", "google.cloud.bigquery": "google-cloud-bigquery",
                  "pyarrow": "pyarrow", "fsspec": "fsspec", "psutil": "psutil", "pandas": "pandas",
                  "sentencepiece": "sentencepiece"}

from src.pilot import kaggle_utils as ku  # standard library only at import time

if not ku.torch_is_usable(ENV["torch"]) or (ACCELERATOR == "gpu" and not ENV["cuda_available"]):
    raise RuntimeError(f"Kaggle torch {ENV['torch']} is too old or has no CUDA; PLAN.md §g needs >= 2.4.")
CONSTRAINTS = os.path.join(WORK, "constraints.txt")
os.makedirs(WORK, exist_ok=True)
with open(CONSTRAINTS, "w") as f:
    f.write(f"torch=={ENV['torch']}\n")

def pip_install(packages):
    cmd = ku.pip_install_command(packages, CONSTRAINTS)
    print("$", " ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout[-3000:], r.stderr[-3000:])
    if r.returncode != 0:
        raise RuntimeError("pip install failed (see above)")

pip_install(PINNED)
missing = []
for module, pip_name in NEEDED_IMPORTS.items():
    if subprocess.run([sys.executable, "-c", f"import {module}"], capture_output=True).returncode != 0:
        missing.append(pip_name)
print("missing imports -> installing:", missing or "none")
if missing:
    pip_install(missing)

CLOCK = ku.SessionClock(start=SESSION_T0)
GPU_LEDGER = os.path.join(PREP, "gpu_time.json")

def gpu_time(label):
    CLOCK.report(label)
    total = ku.update_gpu_ledger(GPU_LEDGER, SESSION_KEY, label, CLOCK.elapsed_hours())
    print(f"[GPU time] total recorded for 00_prepare: {total:.2f} h")
    left = SESSION_LIMIT_H - SAFETY_MARGIN_H - CLOCK.elapsed_hours()
    print(f"[GPU time] {left:.2f} h left before SESSION_LIMIT_H - SAFETY_MARGIN_H")
    if left < 0:
        print("WARNING: past the planned session end; the session may be stopped before the output is saved.")

def run(cmd, log_name, env=None):
    """Run a pipeline command from the repo root; stream its output, keep a log, fail loudly."""
    log = os.path.join(WORK, "logs", log_name + ".log")
    print("$", " ".join(cmd), flush=True)
    res = ku.run_with_budget(cmd, None, log, cwd=REPO, env=env)
    if res["returncode"] != 0:
        raise RuntimeError(f"command failed (exit {res['returncode']}); full log: {log}")
    print(f"[done in {res['seconds'] / 60:.1f} min] log: {log}")

PY = sys.executable
run([PY, "-m", "pytest", "tests/pilot", "-q"], "pytest")
gpu_time("install + tests")

# %% [markdown]
# ## 2. Beauty data -> GRID layout, print counts
#
# `DATA_SOURCE = "mcauley"` (default): download `reviews_Beauty_5.json.gz` and
# `meta_Beauty.json.gz` from the McAuley Lab 2014 release, record URL, size and sha256, and run
# P5's preprocessing (`src/pilot/mcauley.py`): chronological per-user order (stable tie-break),
# P5's seed-2022 user shuffle and id assignment (0-based ids = P5 id - 1), leave-one-out
# (`training` = all but last two, `evaluation` = all but last, `testing` = all). The script stops
# unless the counts are exactly 22,363 users / 12,101 items / 198,502 interactions.
#
# `DATA_SOURCE = "gdrive"` (fallback): GRID's archive. It may name the splits
# `train/validation/test`; missing canonical names are added as relative symlinks in the
# extracted copy; the copy saved to `prepared/` has real folders with the canonical names.

# %%
D = os.path.join(PREP, "data", DATASET_NAME)
if os.path.isdir(D):
    shutil.rmtree(D)
SOURCE_RECORD = {"data_source": DATA_SOURCE}

if DATA_SOURCE == "mcauley":
    RAW_MCAULEY = os.path.join(WORK, "mcauley_raw")
    MCAULEY_REPORT = os.path.join(WORK, "mcauley_report.json")
    run([PY, "-m", "src.pilot.mcauley", D, "--raw-dir", RAW_MCAULEY, "--download",
         "--item-text", ITEM_TEXT_FORMAT, "--report", MCAULEY_REPORT], "mcauley_preprocess")
    SOURCE_RECORD.update(ku.read_json(MCAULEY_REPORT))
    for rec in SOURCE_RECORD["files"]:
        print(f"{rec['file']}: {rec['size_bytes']:,} bytes  sha256 {rec['sha256']}  <- {rec['url']}")
else:
    import tarfile, zipfile, gdown

    RAW = os.path.join(WORK, "grid_raw")
    EXTRACTED = os.path.join(WORK, "grid_extracted")
    os.makedirs(RAW, exist_ok=True)
    archive = gdown.download(id=GDRIVE_FILE_ID, output=os.path.join(RAW, "grid_data"), quiet=False)
    if archive is None:
        raise RuntimeError("gdown download failed (Internet on? Google Drive quota?)")

    def extract(path, dest):
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as z:
                z.extractall(dest)
        elif tarfile.is_tarfile(path):
            with tarfile.open(path) as t:
                t.extractall(dest)
        else:
            raise RuntimeError(f"{path}: neither zip nor tar")

    if os.path.isdir(EXTRACTED):
        shutil.rmtree(EXTRACTED)
    extract(archive, EXTRACTED)
    try:
        found = ku.find_dataset_dir(EXTRACTED, DATASET_NAME)
    except FileNotFoundError:
        # The archive may hold one archive per dataset: extract nested archives once.
        for dirpath, _, files in os.walk(EXTRACTED):
            for name in files:
                p = os.path.join(dirpath, name)
                if zipfile.is_zipfile(p) or tarfile.is_tarfile(p):
                    extract(p, dirpath)
        found = ku.find_dataset_dir(EXTRACTED, DATASET_NAME)
    print("dataset folder in archive:", found)
    print("contents:", sorted(os.listdir(found)))
    print("split folders (canonical -> found):", ku.fix_split_names(found))
    print("copied:", ku.materialize_dataset(found, D))
    SOURCE_RECORD["files"] = [{"file": "grid_data", "url": f"https://drive.google.com/uc?id={GDRIVE_FILE_ID}",
                               "size_bytes": os.path.getsize(archive)}]

def dataset_counts(data_dir, sid_path=None):
    cmd = [PY, "-m", "src.pilot.data", data_dir] + (["--semantic_id_path", sid_path] if sid_path else [])
    r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-3000:])
    return json.loads(r.stdout[r.stdout.index("{"):])

def print_counts(counts):
    for split in ("training", "evaluation", "testing"):
        print(f"{split:<11}", counts.get(split))
    head = ku.headline_counts(counts)
    print(f"\nusers={head['users']:,}  items={head['items']:,} ({head['items_source']})  "
          f"interactions={head['interactions']:,}  avg length={head['avg_length']:.3f}")
    print("expected: users=22,363  items=12,101  interactions=198,502  avg length=8.876")
    warnings = ku.compare_counts(head)
    if warnings:
        print("\n" + "!" * 80 + "\nWARNING: dataset counts differ from the expected Beauty 5-core counts:")
        for w in warnings:
            print("  -", w)
        print("!" * 80)
    else:
        print("counts match the expected values.")
    return head

COUNTS_CLEAN = dataset_counts(D)
HEAD_CLEAN = print_counts(COUNTS_CLEAN)
gpu_time("download + counts")

# %% [markdown]
# ## 3. Item embeddings (flan-t5-xl, fp32) and RQ-KMeans semantic IDs (PLAN.md §a1-a2)
#
# Same commands as `scripts/pipeline/embed_items.sh` and `train_sid.sh`, written out so that
# `trainer.devices=1` (and `trainer.precision=32` for RQ-KMeans) reach every call.
# The RQ-KMeans seed stays at the repo default (42).

# %%
EMB = os.path.join(PREP, "beauty_emb.pt")
SID = os.path.join(PREP, "beauty_sid.pt")
EMB_RUN = os.path.join(WORK, "embeddings")
SID_RUN = os.path.join(WORK, "sid_rkmeans")
os.makedirs(os.path.join(EMB_RUN, "pickle"), exist_ok=True)

# CPU mode: only the accelerator changes (batch size 8 and fp32 as configured; fits in ~30 GB RAM).
ACCEL_OVERRIDES = ["trainer.accelerator=cpu"] if ACCELERATOR == "cpu" else []
N_ITEMS = int(HEAD_CLEAN["items"])

def progress_overrides(total_items):
    """Read-only callback that prints items processed and items/min during prediction."""
    return ["+callbacks.pilot_progress._target_=src.pilot.callbacks.PilotPredictProgressCallback",
            f"+callbacks.pilot_progress.every_n_batches={PROGRESS_EVERY_N_BATCHES}",
            f"+callbacks.pilot_progress.total_items={total_items}"]

run([PY, "-m", "src.inference", "experiment=sem_embeds_inference_flat", f"data_dir={D}",
     f"hydra.run.dir={EMB_RUN}", "callbacks.pickle_writer.should_merge_files_on_main=false",
     "trainer.devices=1", *ACCEL_OVERRIDES, *progress_overrides(N_ITEMS)], "embed_items")
run([PY, "-m", "scripts.merge_predictions", "embeddings", os.path.join(EMB_RUN, "pickle"), EMB],
    "merge_embeddings")
gpu_time("item embeddings")

# %%
SID_COMMON = [f"data_dir={D}", f"embedding_path='{EMB}'", "embedding_dim=2048",
              "num_hierarchies=3", "codebook_width=256", "trainer.devices=1", "trainer.precision=32",
              *ACCEL_OVERRIDES]
run([PY, "-m", "src.train", "experiment=rkmeans_train_flat", *SID_COMMON,
     "trainer.strategy=auto", "trainer.sync_batchnorm=false", "++should_skip_retry=True",
     f"hydra.run.dir={SID_RUN}/train",
     f"callbacks.model_checkpoint.dirpath={SID_RUN}/train/checkpoints"], "rkmeans_train")
import glob
RK_CKPT = max(glob.glob(f"{SID_RUN}/train/checkpoints/*.ckpt"), key=os.path.getmtime)
print("RQ-KMeans checkpoint:", RK_CKPT)
os.makedirs(f"{SID_RUN}/infer/pickle", exist_ok=True)
run([PY, "-m", "src.inference", "experiment=rkmeans_inference_flat", *SID_COMMON,
     f"ckpt_path='{RK_CKPT}'", f"hydra.run.dir={SID_RUN}/infer",
     "callbacks.pickle_writer.should_merge_files_on_main=false", *progress_overrides(N_ITEMS)],
    "rkmeans_inference")
run([PY, "-m", "scripts.merge_predictions", "sids", f"{SID_RUN}/infer/pickle", SID], "merge_sids")

COUNTS_CLEAN = dataset_counts(D, SID)
print("semantic-ID table shape:", COUNTS_CLEAN.get("sid_table_shape"), "(expected [4, 12101])")
HEAD_CLEAN = print_counts(COUNTS_CLEAN)
gpu_time("RQ-KMeans semantic IDs")

# %% [markdown]
# ## 4. 1% bandwagon poisoned dataset (`poison.sh`, strategy `unpopular`, seed 2)
#
# Fake users are added to `training/` only; `evaluation/`, `testing/` and `items/` are
# copied from the clean data. The semantic-ID table is unchanged (no new items).

# %%
D_SPAM = os.path.join(PREP, "data", f"{DATASET_NAME}_spam_{POISON_STRATEGY}")
if os.path.isdir(D_SPAM):
    shutil.rmtree(D_SPAM)
run(["bash", "scripts/pipeline/poison.sh", D, D_SPAM, POISON_STRATEGY, str(POISON_SEED)], "poison")
MANIFEST = os.path.join(D_SPAM, "forget_manifest.json")
manifest = ku.read_json(MANIFEST)
print(json.dumps(ku.manifest_summary(manifest), indent=2))
shutil.copy2(MANIFEST, os.path.join(PREP, "forget_manifest.json"))

COUNTS_SPAM = dataset_counts(D_SPAM)
tr_clean, tr_spam = COUNTS_CLEAN["training"], COUNTS_SPAM["training"]
print(f"training users: clean {tr_clean['rows']:,} -> poisoned {tr_spam['rows']:,} "
      f"(+{tr_spam['rows'] - tr_clean['rows']}, manifest n_spam_users={manifest['n_spam_users']})")
print(f"training interactions: clean {tr_clean['interactions']:,} -> poisoned {tr_spam['interactions']:,}")
assert tr_spam["rows"] - tr_clean["rows"] == manifest["n_spam_users"], "fake-user count mismatch"
for split in ("evaluation", "testing"):
    same = COUNTS_SPAM[split] == COUNTS_CLEAN[split]
    print(f"{split}: {'identical to the clean data' if same else 'WARNING: differs from the clean data'}")
gpu_time("poisoning")

# %% [markdown]
# ## 5. Save `prepared/` (versions, counts, marker)

# %%
freeze = subprocess.run([PY, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
with open(os.path.join(PREP, "versions.txt"), "w") as f:
    f.write(f"# python {platform.python_version()}\n# torch {ENV['torch']} (CUDA {ENV['cuda']})\n")
    f.write(f"# accelerator {ACCELERATOR}\n# GPU {ENV['gpu']}\n# torch arch list {ENV['arch_list']}\n")
    f.write(f"# repo {REPO_URL} @ {BRANCH} commit {GIT_COMMIT}\n")
    f.write(f"# data source {DATA_SOURCE}" + (f" (item text format {ITEM_TEXT_FORMAT})" if DATA_SOURCE == "mcauley" else "") + "\n")
    for rec in SOURCE_RECORD.get("files", []):
        f.write(f"# data file {rec['file']} url {rec['url']} size_bytes {rec['size_bytes']} "
                f"sha256 {rec.get('sha256', 'n/a')}\n")
    f.write(f"\n{freeze}")

marker = {
    "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    "git_commit": GIT_COMMIT, "branch": BRANCH,
    "paths": {"clean_data": "data/beauty", "poisoned_data": f"data/{DATASET_NAME}_spam_{POISON_STRATEGY}",
              "embeddings": "beauty_emb.pt", "semantic_ids": "beauty_sid.pt",
              "forget_manifest": "forget_manifest.json"},
    "counts_clean": COUNTS_CLEAN, "headline_clean": HEAD_CLEAN, "counts_poisoned": COUNTS_SPAM,
    "count_warnings": ku.compare_counts(HEAD_CLEAN),
    "poison": ku.manifest_summary(manifest),
    "rkmeans_checkpoint": os.path.basename(RK_CKPT),
}
with open(os.path.join(PREP, "PREPARED_OK.json"), "w") as f:
    json.dump(marker, f, indent=2)
subprocess.run(["du", "-sh", PREP])
subprocess.run(["find", PREP, "-maxdepth", "3"])
gpu_time("end of 00_prepare")

# %% [markdown]
# ## Next: keep this output as a dataset
#
# 1. This notebook must have been run with **Save Version -> Save & Run All (Commit)**.
# 2. Open the saved version -> **Output** tab: `prepared/` should be listed.
# 3. In `01_train`: **Add Input -> Your Work -> Notebooks -> 00_prepare** (the notebook
#    output is attached read-only under `/kaggle/input/...`). `01_train` finds it through
#    `prepared/PREPARED_OK.json`.
#    (Optional: **New Dataset** from this output, if you prefer a dataset to a notebook input.)
