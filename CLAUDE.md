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
- Item text (input of the flan-t5-xl embeddings): the TIGER paper fields
  **title, price, brand, categories**.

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
