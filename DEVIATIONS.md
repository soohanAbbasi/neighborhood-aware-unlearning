# Deviations

## Data conversion (`src/pilot/beauty_data.py`) vs. P5

The conversion follows P5's `preprocess/data_preprocess_amazon.ipynb`
(https://github.com/jeykigung/P5) for reading, rating filter, per-user chronological order
(stable sort, ties keep file order) and the 5-core filter (ported verbatim; a no-op on
`reviews_Beauty_5.json.gz`). Where GRID's preprocessed Beauty archive differs from P5, we match
GRID (decision recorded in `CLAUDE.md`):

| Step | P5 | Ours (= GRID archive) |
|---|---|---|
| User ids | `random.seed(2022)`, users shuffled, numbered 1..U in shuffled order | 0-based, numbered in first-appearance order of the reviews file (no shuffle) |
| Item ids | 1..I by first appearance over the shuffled users | 0-based, by first appearance over users in id order |
| Split rows | P5 builds no per-split rows | `training` = sequence without its last two items (not truncated); `evaluation` = sequence without its last item, last 21 items kept; `testing` = last 21 items |
| Item text | P5 builds no item text | `Title: {title}; Brand: {brand}; Categories: {first category path}; Price: {price}; ` (missing brand `Unknown`, missing title or price `nan`) |

Effect of the truncation: 1,019 users have more than 21 interactions; their `evaluation` and
`testing` rows are shortened. Interactions per split: training 153,776, evaluation 160,985,
testing 182,329.

## Data conversion vs. GRID's archive

Checked in the development container (GRID archive downloaded for the check only; no GRID data
is in this repository): same shard names (`partition_<k>`, 128 users per shard; items
`data_<k>`, 512 per shard), and every row of every split and of `items/` is equal, in the same
order.

Not written by us (no step of the pipeline reads them):
- `text` and `embedding` per item in each split row of GRID's archive;
- `embedding` (768-dimensional, source not documented) in GRID's `items/`.
  The repo computes its own flan-t5-xl embeddings from `items/` `text`. (Only
  `bandwagon.py --method segment --segment_by embedding` would read item embeddings;
  `poison.sh` uses `--method bandwagon`.)
