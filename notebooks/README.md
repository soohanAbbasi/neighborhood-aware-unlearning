# Pilot notebooks (Kaggle)

Each notebook is a percent-format script (`*.py`, the source) plus the generated `*.ipynb`:

    python -m src.pilot.notebook notebooks/00_prepare.py notebooks/00_prepare.ipynb

## 00_prepare

Builds the clean Beauty dataset, flan-t5-xl item embeddings, RQ-KMeans semantic IDs and the
poisoned training data (bandwagon 1%, `unpopular`, seed 2) with `labels.csv`, into
`/kaggle/working/prepared/`, and ends with a SUMMARY block.

- `ACCELERATOR = "gpu"` (default; Kaggle Accelerator "GPU T4 x2", one GPU used) or `"cpu"`
  (Accelerator "None"). Internet on in both cases.
- `RESUME = True`: if a previous 00_prepare output is attached as input, its embeddings and
  SID table are verified and reused, and the embedding and RQ-KMeans steps are skipped.
  Semantic IDs are never recomputed when a verified SID table exists.
- `prepared/beauty.tar`, `prepared/logs.tar` and `prepared/beauty_spam_unpopular.tar` are
  single-file copies of those folders, refreshed after every step. (Version 3's output had
  the top-level files but empty `beauty/` and `logs/` folders; the cause was not identified.)

### Measured speed

| Where | Step | Measured |
|---|---|---|
| Kaggle CPU session (Version 3, commit 3289784, `ACCELERATOR="cpu"`) | flan-t5-xl embeddings, 12,101 items | 520.7 min, 23.2 items/min |
| Development container, 4 CPU cores (160-item sample) | flan-t5-xl embeddings | ~86 items/min (not representative of Kaggle) |
| Development container, 4 CPU cores | RQ-KMeans train / inference (2048-dim) | 703 s / 55 s |

On Kaggle CPU the embeddings alone take ~8.7 h, so a cpu-mode run from scratch does not fit
`SESSION_LIMIT_H = 9.0` together with the other steps; resume from the output that already
holds the embeddings and SID table.

## 01_train

TIGER training and test evaluation on one Kaggle T4 (Accelerator "GPU T4 x2", one GPU
used; Internet on). Input: the 00_prepare output, found automatically under
`/kaggle/input` (the `.tar` copies are used if its folders are missing). The SID table must
match the verified table (sha256 `5239c3d71773...` and its statistics), and the clean splits
must match `beauty_report.json`.

- `RUN = "clean"` (Beauty) or `"poison"` (`beauty_spam_unpopular`, labels cross-check).
- `MODE = "smoke"`: `SMOKE_STEPS = 300` optimizer steps with validation as configured, then
  `smoke_report.json`. Optimizer steps are batches / 16 (`accumulate_grad_batches`), and
  validation runs every 1600 batches = 100 optimizer steps.
- `MODE = "full"`: repo training config on one device. Training ends by early stopping
  (patience 10 validations) or `max_steps`. The training iterator is unbounded, so epochs never
  end. Training stops at a validation when the next one would end after
  `SESSION_LIMIT_H - EVAL_RESERVE_H`, and prints `RESUME NEEDED`. Attach that version's
  output and run again: training continues from `run/checkpoints/last.ckpt`, and finished
  stages (`pilot_state.json`) are skipped.
- After training: best checkpoint (`val/recall@5`) on the test split with beam 10,
  unconstrained -> `metrics.json` and the reproduction gate. Then beam 20 + constrained ->
  `metrics_beam20_constrained.json` (see DEVIATIONS.md for the constrained-decoding fix).
- `MODE = "profile"`: speed audit, measurement only (SPEED_AUDIT.md section 7). Throwaway
  runs of `PROFILE_STEPS = 8` optimizer steps without validation: fp32 with 0/1/2 dataloader
  workers, fp16 AMP, and on T4 x2 DDP on 2 GPUs (accumulation 8), all at 512 users per
  optimizer step -> `profile_report.json` (host vs GPU time per micro-batch, speedups,
  peak and worst-case memory, projected hours). Nothing is trained for real. A CPU
  rehearsal (tiny batches) ran it end to end, including the worst-case pass at 512 windows.
- `TRAIN_EXTRA` / `EVAL_EXTRA` are empty (repo config). They are recorded in every report.

A CPU rehearsal here (tiny batches and steps, not representative of speed or quality) used
the notebook code unchanged except the repo URL, the T4 check, the SID fingerprint of a
local stand-in table, and these overrides. It covered: smoke; full session 1 stopped by the
clock (RESUME NEEDED); session 2 resumed from step 12 to 16; session 3 ran evaluation only.
In this container, training steps with the default batches (32 users expanded to up to 512
prefix windows of up to 480 tokens) used 3-12 GB of RAM on CPU. GPU memory on the T4 is
measured by the smoke run.
