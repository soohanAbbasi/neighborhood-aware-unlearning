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

`SemanticIDGenerativeRecommender._beam_search_one_step`
(`src/models/modules/semantic_id/tiger_generation_model.py`, `should_check_prefix=True`)
applied the first-hierarchy prefix mask a second time with the wrong shape. A 1-D
`[num_embeddings]` mask indexed `[batch, num_embeddings]` logits along the batch dimension:
this raises an IndexError whenever batch != num_embeddings (and masks whole rows when they are
equal). So constrained decoding never worked. No config in either upstream repo sets
`should_check_prefix`.

Upstream (checked before any GPU run):
- snap-research/GRID `main` @ `2fe3475b2d369580234093f35d52b1a2f54d0472` (all 11 commits
  fetched): the same code (identical AST of the `should_check_prefix` block), unchanged since
  the initial upload `c893c37`. No fix on `main`.
- pierre-lubitzsch/neighborhood-aware-unlearning `main` @
  `43c7fa78774e21a7207c29d744eb196dbb52ac14` (only branch, 2 commits): the file is
  byte-identical to our `main`; the block comes unchanged from `bf44697`. No fix.
- GRID pull request #31 (not merged; commit `c071f35`, 2026-06-23) makes the same change: its
  block has an AST identical to our fixed block (only the comments differ). The other open PRs
  (#23, #28, #29, #30, #32) do not touch this file.

Our fix is kept (upstream `main` has none). Exact diff (the only change to this file):

```diff
@@ -316,7 +316,11 @@ class SemanticIDGenerativeRecommender(TransformerBaseModule):
                         dim=1,
                     )
                 ).reshape(-1, self.num_embeddings_per_hierarchy)
-            candidate_logits[~valid_prefix_mask] = float("-inf")
+                # Pilot fix: this line was one level up, so it also ran for the first
+                # hierarchy, where the mask is 1-D [num_embeddings] and was already applied
+                # above; indexing [batch, num_embeddings] logits with it raised an IndexError
+                # whenever batch != num_embeddings (constrained decoding never ran).
+                candidate_logits[~valid_prefix_mask] = float("-inf")
 
         # Decode-time filter: at the final hierarchy, mask logits that would
         # complete a forbidden SID.
```

The default `should_check_prefix=False` path does not change: training, validation and the
reproduction gate (beam 10, unconstrained) use it. Only the secondary result (beam 20 +
constrained) uses the fixed path.

Tests (`tests/pilot/test_constrained_decoding.py`). The full-search tests use the real model,
built from `tiger_train_flat` with tiny sizes, on a toy table of 200 items with 32 codes per
level:
- `test_full_beam_search_constrained_generates_only_valid_items[beam-batch]`: beams 5 and 20 x
  batch sizes 1, 2, 3, 7, 8, 16. Every generated SID is an item (0 invalid), with finite
  positive probabilities and distinct beams per user.
- `test_full_beam_search_unconstrained_does_generate_invalid_ids`: control. The same model
  without the constraint emits non-item SIDs.
- `test_unconstrained_bit_identical_before_and_after_fix[beam-batch]`: beams 10 and 20 x
  batch sizes 1, 3, 8, 16, fixed seed and input. The ids and probabilities from the fixed method
  and from the upstream method are bit-identical (`torch.equal`).
- `test_fix_differs_from_upstream_by_exactly_the_moved_line`: the code lines (comments
  ignored) of the current method and the upstream method differ by exactly the moved line.
- `test_upstream_constrained_path_crashed`: the upstream method raises the IndexError.
- `test_first_step_keeps_valid_first_codes_for_any_batch_size`,
  `test_second_step_keeps_only_existing_items`, `test_unconstrained_default_unchanged`:
  single-step checks on a stub.

The upstream method is stored verbatim in `tests/pilot/data/upstream_beam_search_one_step.py.txt`
(source commit, file sha256 and line range in its header), so these tests also run in the
depth-1 clone on Kaggle. On the pre-fix file, the 12 constrained full-search cases, the
first-step test and the diff test fail (14 of 26). On the fixed file, all 26 pass.
