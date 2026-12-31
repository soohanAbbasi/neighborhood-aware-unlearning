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
