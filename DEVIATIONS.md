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

## Semantic IDs built on CPU (fp32)

The semantic IDs used by the pilot (`beauty_sid.pt`, shape [4, 12101]) and the flan-t5-xl
item embeddings they come from were computed on a Kaggle CPU session (00_prepare Version 3,
commit 3289784, `ACCELERATOR="cpu"`), not on a GPU: fp32 throughout, the repo's batch sizes,
RQ-KMeans seed 42. The repo default for the RQ-KMeans train and inference configs is
`bf16-mixed` on GPU; we use precision 32 in both modes. The values are not bit-identical to a
GPU build (floating-point results differ between devices). All later runs reuse this exact
table: 00_prepare verifies it (SID checks, its recorded statistics, and the attached codebook
applied to the attached embeddings reproduces it exactly) and never recomputes it.

## Constrained decoding fix (secondary evaluation only)

`SemanticIDEncoderDecoder._beam_search_one_step` (`should_check_prefix=True`) applied the
first-hierarchy prefix mask a second time with the wrong shape: a 1-D `[num_embeddings]`
mask indexed `[batch, num_embeddings]` logits, which raises an IndexError whenever
batch != num_embeddings. So constrained decoding never ran. The fix moves that line into the
`else` branch, where the mask is `[beams, num_embeddings]` (as the code intends). The default
`should_check_prefix=False` path, which is used for training, validation and the
reproduction gate (beam 10, unconstrained), does not change. Only the secondary result (beam 20 +
constrained) uses the fixed path. Test: `tests/pilot/test_constrained_decoding.py`.
