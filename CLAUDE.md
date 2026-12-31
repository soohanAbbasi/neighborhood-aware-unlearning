# CLAUDE.md

## Goal
Pilot for **code-level poisoning detection in TIGER** on Amazon-2014 Beauty: inject fake users
(the repo's bandwagon attack, `scripts/pipeline/poison.sh`) into the training data and test
whether TIGER's training loss at each semantic-ID code level separates fake from real users.

## Base code
Fork of NAU (https://github.com/pierre-lubitzsch/neighborhood-aware-unlearning), itself built
on Snap's GRID (Hydra + PyTorch Lightning). License: non-commercial research only; keep
`LICENSE` and `notices.txt`. Work on branch `fresh-start`.

## Data
- Official McAuley Lab 2014 files from https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html:
  `reviews_Beauty_5.json.gz` (5-core reviews) and `meta_Beauty.json.gz` (item metadata).
- Expected after preprocessing: **22,363 users / 12,101 items / 198,502 interactions**.
  Check and print the actual counts; if they differ, stop and report (do not change filters
  to force a match).
- Output in the repo's GRID layout (`training/`, `evaluation/`, `testing/`, `items/`; GZIP
  TFRecords, 0-based item ids that index the semantic-ID table directly).
- **Match GRID's preprocessed archive, not P5**, where they differ (listed in `DEVIATIONS.md`):
  - item text (input of the flan-t5-xl embeddings): GRID's template, exactly:
    `Title: {title}; Brand: {brand}; Categories: {first category path}; Price: {price}; `
    (same fields, order and separators; missing brand -> `Unknown`, missing title or price -> `nan`);
  - user ids in first-appearance order of the reviews file (no P5 seed-2022 shuffle); item ids
    in first-appearance order over those users' chronological sequences;
  - `evaluation/` and `testing/` keep only the last 21 items; `training/` is not truncated.

## Fixed thresholds (decided before any run; never change them after any run)
- **Reproduction gate** (clean TIGER, Beauty test split, repo default decoding: beam 10,
  unconstrained): **Recall@10 >= 0.045 AND NDCG@10 >= 0.024**. If the gate fails, stop and
  report; do not continue to the poisoned analysis.
  References: GRID TIGER RQ-KMeans 0.0639 / 0.0347; NAU retrained NDCG@10 0.03766.
- Secondary result (not used for the gate): beam 20 + constrained decoding, reported separately.
  Always record beam width and the constraint flag with every metric.
- **Go/no-go** (poisoned run, per-level loss trajectories; the labels are never used for tuning):
  AUROC >= 0.80 -> go; 0.60-0.80 -> weak signal, add more signals; < 0.60 -> stop and rethink.
- Always report a **history-length-only baseline** AUROC. If it is within 0.02 AUROC of our best
  score, mark the result "inconclusive (length confound)".

## Run settings
- Seed 2 for data, poisoning and TIGER training; RQ-KMeans keeps the repo default seed 42.
- Poison: the repo's bandwagon attack (`poison.sh`), 1% fake users, target strategy `unpopular`.
  Fake users go into the training data only; save labels user_id -> is_fake.
- Loss trajectories: offline scoring of weights-only snapshots; per user all n-1
  "full prefix -> next item" windows, per code level. The number of snapshots (target 20-40)
  is decided after a short smoke run. The optimized training loss is not changed.
- Kaggle: T4, `trainer.devices=1`, `trainer.precision=32` for RQ-KMeans, checkpoint + resume
  (session limit).
- OOM rule (pre-registered before the T4 smoke run): if the T4 smoke run hits CUDA OOM,
  halve `data_loading.train_dataloader_config.dataloader.batch_size_per_device` (32 -> 16)
  and `data_loading.train_dataloader_config.dataloader.collate_fn.max_batch_size`
  (512 -> 256), and double `trainer.accumulate_grad_batches` (16 -> 32), so the effective
  batch per optimizer step stays the same (512 users). Every setting counted in training
  batches is scaled with the accumulation, so validation, early stopping and checkpoints happen
  at the same optimizer steps as before: double `trainer.val_check_interval` (1600 -> 3200;
  validation every 100 optimizer steps, early-stopping patience 10 validations = 1000 optimizer
  steps). Settings counted in optimizer steps or validations stay unchanged:
  `trainer.log_every_n_steps`, `max_steps`/`min_steps` (incl. `SMOKE_STEPS`), early-stopping
  `patience`, ModelCheckpoint (saves at validation), and the TrainTimer clock and projections
  (they read the run's actual accumulation and interval). Any snapshot interval added later must
  be defined in optimizer steps. The four overrides are `src/pilot/train_run.py`
  `OOM_RULE_OVERRIDES`; `tests/pilot/test_oom_rule.py` checks that only these keys change and
  that the schedule in optimizer steps is identical. Record it in DEVIATIONS.md. No other
  training change without asking the user.

## Workflow
- Claude writes code and tests here (CPU container; no GPU).
- The user runs the notebooks on Kaggle (T4 GPU, internet on) and pastes the results back.
- Never invent or estimate results. If something cannot be run here, say so and give the exact
  command or notebook cell to run on Kaggle.

## Rules
- Code comments and docstrings in English.
- Never change thresholds (reproduction gate, go/no-go cut-offs, filters) after seeing results.
- Commit and push after each completed step.
- Read the actual source before editing; never assume file or function names.
- New options go behind Hydra flags that default to off, so the original pipeline is unchanged.
- Small pytest unit tests on toy data for every new function.
