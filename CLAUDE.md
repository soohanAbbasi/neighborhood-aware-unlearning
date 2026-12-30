# Pilot: code-level poisoning detection in TIGER

## Goal
Pilot for code-level (semantic-ID level) poisoning detection in the TIGER generative
recommender on Amazon-2014 Beauty.

## Data
- Source: official McAuley Lab 2014 files `reviews_Beauty_5.json.gz` and `meta_Beauty.json.gz`,
  linked from https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html
- Expected counts: 22,363 users / 12,101 items / 198,502 interactions. Check and print the
  actual counts; stop if they differ.
- Item text: the TIGER paper fields (title, price, brand, categories).

## Workflow
- Claude writes code and tests in this repo.
- The user runs the notebooks on Kaggle (T4 GPU, internet on) and pastes the results back.

## Rules
- Code comments in English.
- Never change thresholds after seeing results.
- Commit and push after each step.
