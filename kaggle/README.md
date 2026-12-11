# Kaggle notebooks for the pilot

Two notebooks. Each is also stored as a percent-format `.py` file. The `.py` file is the
source: after editing it, run `python kaggle/build_notebooks.py`.
`tests/pilot/test_build_notebooks.py` checks that each `.ipynb` matches its `.py`.

| Notebook | What it does |
|---|---|
| `00_prepare` (run once) | pinned install + `pytest tests/pilot`; Beauty from the McAuley Lab 2014 files with P5 preprocessing (default) or GRID's Drive archive (`DATA_SOURCE="gdrive"`); counts; flan-t5-xl item embeddings; RQ-KMeans SIDs (precision 32, seed 42); 1% bandwagon poisoned data (unpopular, seed 2) -> `/kaggle/working/prepared/` |
| `01_train` (`RUN`, `MODE`) | `smoke`: about 300 optimizer steps and a timing/projection report. `full`: training with snapshots (resumable), primary + secondary evaluation, offline scorer, zip |

Every notebook clones `REPO_URL` @ `BRANCH` (first code cell). It also checks that the GPU is a
Tesla T4 and that the torch build has `sm_75`, and stops otherwise. It uses one GPU
(`CUDA_VISIBLE_DEVICES=0`, `trainer.devices=1`), also on T4 x2.

## Data source (00_prepare)
- **Default `DATA_SOURCE = "mcauley"`:** downloads `reviews_Beauty_5.json.gz` and
  `meta_Beauty.json.gz` (https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html; files
  on snap.stanford.edu), writes URL, size and sha256 of each into `prepared/versions.txt`, and
  runs `src/pilot/mcauley.py`, a port of P5's `preprocess/data_preprocess_amazon.ipynb`:
  per-user chronological order with a stable tie-break (file order), 5-core check, P5's
  `random.seed(2022)` user shuffle and id assignment, 0-based ids (P5 id - 1), leave-one-out
  (`training` = all but the last two items, `evaluation` = all but the last, `testing` = all).
  It stops unless the counts are exactly 22,363 users / 12,101 items / 198,502 interactions
  (checked in the development container on the real files: exact match, k-core filter a no-op).
- **`ITEM_TEXT_FORMAT = "grid"`** (default): the item text written to `items/` (input of
  flan-t5-xl), copied from GRID's archive: `Title: ...; Brand: ...; Categories: [...]; Price: ...; `
  (missing brand `Unknown`, missing title/price `nan`, first category path). Checked: equal to
  GRID's text for all 12,101 Beauty items.
- **Known differences from GRID's archive** (checked row by row): GRID numbers users by first
  appearance in the reviews file and items by first appearance over those users (P5 without the
  seed-2022 shuffle), and keeps only the last 21 items in `evaluation/` and `testing/`.
  With those two rules, all 22,363 rows of every split equal GRID's archive.
- **Fallback `DATA_SOURCE = "gdrive"`:** GRID's preprocessed archive (Google Drive, gdown); it
  can fail with Google's "Too many users have viewed or downloaded this file recently".

## CPU vs GPU
- **`00_prepare` can run on CPU** (`ACCELERATOR = "cpu"` in its run-parameters cell, Kaggle
  accelerator **None**). The T4 check is skipped; flan-t5-xl embeddings and RQ-KMeans run on
  CPU in fp32 (`trainer.accelerator=cpu`, repo batch sizes unchanged, i.e. 8 for the
  embeddings, within ~30 GB RAM). Embedding and SID inference print `[progress] ... items/min`
  lines. Outputs (`prepared/`) have the same files, format and location as in GPU mode.
  `gpu_time.json` then records CPU session time (the file name is kept).
  The CPU runtime of the embedding pass has not been measured; check the first
  `[progress]` lines for the ETA.
  The SIDs are not guaranteed to equal a GPU run's: k-means++ draws from the CPU random
  generator instead of the CUDA one (same seed 42), and fp32 sums can differ slightly.
  `01_train` reads whatever `00_prepare` produced.
- **`01_train` needs a GPU (Tesla T4).** It stops if none is found.

## Kaggle settings (every notebook)
- **Accelerator: GPU T4 x2** (`00_prepare` in CPU mode: None). Do not use P100.
- **Internet: on.** The notebooks need pip, GitHub, Google Drive (gdown) and Hugging Face.
- **Session limit:** `SESSION_LIMIT_H` in the first code cell (default 9.0 h). Check the limit
  shown in the Kaggle UI and change it if it differs. Work is planned to end
  `SAFETY_MARGIN_H` (0.75 h) before it.
- Run with **Save Version -> Save & Run All (Commit)**. Kaggle keeps `/kaggle/working/` only
  for committed versions, and a committed version can be attached as an input later.
- Import a notebook: Kaggle -> Create -> New Notebook -> File -> Import Notebook -> upload
  the `.ipynb` from this folder.


## Kaggle CLI (alternative to importing notebooks by hand)
`kaggle/jobs/<job>/` holds `kernel-metadata.json` and a copy of the notebook (written by
`build_notebooks.py`). Metadata: private, `enable_gpu`, `enable_internet`,
`machine_shape: NvidiaTeslaT4` (also passed as `kaggle kernels push --accelerator`; the CLI
help calls this shape "GPU T4 x2"; there is no single-T4 shape, the notebooks use one GPU).
`01_train` lists `abbasi110/sidsec-00-prepare` in `kernel_sources`.
`kaggle/jobs/00_prepare_cpu/` is the CPU variant of the same kernel (`enable_gpu: false`, no
accelerator, internet on); its `job_params.json` sets `ACCELERATOR="cpu"`.
The CLI cannot cancel a running or queued version: cancel it in the Kaggle UI.

Needs `pip install kaggle` and `KAGGLE_API_TOKEN` in the environment.
```
python scripts/kaggle_job.py push 00_prepare        # or: push 00_prepare_cpu
python scripts/kaggle_job.py wait 00_prepare        # polls every 5 min until complete/error
python scripts/kaggle_job.py fetch 00_prepare       # outputs + log -> results/kaggle/00_prepare/, then summary
python scripts/kaggle_job.py push 01_train --set RUN=clean --set MODE=smoke
python scripts/kaggle_job.py log 01_train --tail 40
```
`--set KEY=VALUE` rewrites `RUN`, `MODE`, `SNAPSHOT_EVERY_K` (or any top-level assignment) in
a staged copy only. Resuming a full run still needs the previous `01_train` version as an
input (add it to `kernel_sources`); this is not automated yet.

## Order

### 1. `00_prepare`
- Inputs: none.
- Commit it. Its runtime has not been measured. The flan-t5-xl download (about 11 GB) and the
  embedding pass are the slow steps.
- Check the log for: `pytest` passes; counts (users 22,363 / items 12,101 / interactions
  198,502, or a `WARNING`); SID table shape `[4, 12101]`; manifest summary (`n_spam_users`
  around 226, `target_strategy: unpopular`, `seed: 2`).
- Output: `prepared/` (`data/beauty`, `data/beauty_spam_unpopular`, `beauty_emb.pt`,
  `beauty_sid.pt`, `forget_manifest.json`, `versions.txt`, `PREPARED_OK.json`, `gpu_time.json`).

### 2. `01_train`, `RUN="clean"`, `MODE="smoke"`
- Inputs: **Add Input -> Your Work -> Notebooks -> `00_prepare`**.
- Commit it, or run it interactively. It trains for 300 optimizer steps (3 validations,
  one every 100 optimizer steps).
- Download: `outputs/pilot/clean/smoke_report.json`. Send it back; `SNAPSHOT_EVERY_K` is
  chosen from it (target 20-40 snapshots).

### 3. `01_train`, `RUN="clean"`, `MODE="full"`, `SNAPSHOT_EVERY_K=<from step 2>`
- Inputs: `00_prepare`.
- Commit it. Training stops by itself `SAFETY_MARGIN_H` (0.75 h) before `SESSION_LIMIT_H`
  (default 9.0 h) if it has not finished.
- **Resume:** open the notebook -> Edit -> **Add Input -> Your Work -> Notebooks ->
  `01_train`** (the version that just ran). Remove any older `01_train` input of the same
  RUN. Keep `00_prepare`. Do not change `RUN`, `MODE` or `SNAPSHOT_EVERY_K`. Then **Save &
  Run All** again. The notebook copies `run/<RUN>/` and `outputs/pilot/<RUN>/` back and
  continues from `last.ckpt` with the same `hydra.run.dir`. Repeat until the log shows
  `TRAINING FINISHED`.
- After training: primary evaluation -> `metrics.json`; **REPRODUCTION GATE PASS/FAIL**
  (Recall@10 >= 0.045, NDCG@10 >= 0.024, beam 10, unconstrained); secondary evaluation
  (beam 20, constrained) -> `metrics_beam20_constrained.json`; scorer -> `loss_traj.npz`,
  `score_meta.json`. A stage is skipped when less than `MIN_STAGE_H` (1 h) is left. Rerun
  with the same input procedure: stages that are already done are skipped.
- Download: `pilot_clean.zip` (= `outputs/pilot/clean/`).

### 4. Gate
- **FAIL:** stop and report (CLAUDE.md). Do not run step 5.
- **PASS:** continue.

### 5. `01_train`, `RUN="poison_bandwagon_1pct"`, `MODE="full"`, same `SNAPSHOT_EVERY_K`
- Inputs: `00_prepare` (plus the previous `01_train` version of this RUN when resuming).
  Use a **separate copy of the notebook** (e.g. `01_train_poison`), so the clean run's
  inputs and outputs stay apart. Resume works as in step 3.
- Evaluation runs on the clean test split. It also reports SH@k / ASI@k for the target item
  in the manifest. The scorer also writes `labels.csv`.
- Download: `pilot_poison_bandwagon_1pct.zip`.

## What to download at the end
- `outputs/pilot/clean/` (via `pilot_clean.zip`): `run_meta.json`, `metrics.json`,
  `metrics_beam20_constrained.json`, `gate.json`, `loss_traj.npz`, `score_meta.json`,
  `smoke_report.json`, `gpu_time.json`.
- `outputs/pilot/poison_bandwagon_1pct/` (via `pilot_poison_bandwagon_1pct.zip`): the same,
  plus `labels.csv` and without `gate.json`.
- Optional: `run/<RUN>/train.log` and the eval logs, if something looks wrong.

## GPU quota
Kaggle allows about 30 GPU hours per week. Every major cell prints the elapsed session time.
`gpu_time.json` adds up the time over all sessions of a run, including resumed sessions.

## Not verified here
These notebooks were not run in the development container, which has no GPU, cannot reach
Google Drive or Hugging Face, and has no Kaggle. Unknown until the first Kaggle run:
- the archive layout and the dataset counts;
- runtime and memory on a T4, including the beam-20 constrained evaluation;
- whether the Kaggle image needs more packages than the pinned list.
