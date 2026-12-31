# Speed audit: TIGER training on one Kaggle T4

Status: audit only. **No default was changed.** Every option below keeps the model, the
windows (`collate_with_sid_causal_duplicate`, max 512 windows per micro-batch), 512 users per
optimizer step and the schedule in optimizer steps. Each option still needs the user's
decision (CLAUDE.md: no other training change without asking).

Starting point: the T4 smoke run (repo config, one device, fp32) gave 0.068 optimizer
steps/s (14.7 s/step), 164 s per validation, and peak GPU memory 10.16 GB allocated /
15.14 GB reserved. That projects to 22.7 h for 5k optimizer steps and 45.4 h for 10k.

Measurements in this document come from three places:
- **This CPU container** (4 vCPU, no GPU): `scripts/speed_audit_cpu.py`, the 2-rank DDP run in
  section 3, and the tests.
- **The T4 smoke run:** the numbers above.
- **Kaggle, not yet run:** everything GPU-side beyond the smoke run must be measured there
  with 01_train `MODE = "profile"` (section 7).

Numbers marked *projection* are arithmetic on these measurements with a stated speed-up
assumption. They are not results.

## 1. Where one training step spends its time

Measured with `scripts/speed_audit_cpu.py` on the full Beauty training split, repo config:

| quantity | value |
|---|---|
| dataloader per micro-batch (32 users), main process, CPU | **0.058 s** (read + preprocess 0.035 s, collate 0.023 s; 199 micro-batches) |
| windows per micro-batch (200 micro-batches) | mean 416, median 422, p90 486, p99 508, max 510 (cap 512) |
| tokens per window | always padded to 120 (30 items × 4 codes); the encoder sees 150 positions (plus 1 separator per item) |
| real tokens / padded tokens | **26 %** (longest window per micro-batch: mean 94 tokens) |
| training FLOPs (forward + backward) | **6.40 GFLOP per window**, the same for every window because all are padded to 120; 2.02-2.30 TFLOP per measured micro-batch |
| per optimizer step (16 micro-batches × 416 windows) | **42.7 TFLOP** |
| FLOP split (forward) | encoder 91 %, decoder 9 %. In each encoder layer the 1024×1024 hidden linear of the 2-layer MLP (`model.mlp_layers: 2`) is 14.7 % of all forward FLOPs. matmul 93 %, attention bmm 7 % |

**What follows for the T4:**
- **GPU side.** At 14.7 s/step, 42.7 TFLOP/step is 2.9 TFLOP/s, about 36 % of the T4's fp32
  peak (8.1 TFLOP/s). The step is **bound by GPU fp32 matrix-multiply throughput**.
- **Data side.** The data path needs 16 × 0.058 = 0.93 s of CPU per optimizer step here, and it
  runs in the dataloader worker in parallel with the GPU. One worker can supply about 17
  micro-batches/s; the GPU consumes 1.1/s.
- **Verdict.** On this CPU, data loading is **not** the bottleneck by a factor of about 15.
- **Not measured yet.** Kaggle's CPU speed per core is unknown (00_prepare's flan-t5 embedding
  ran 3.7× slower there than here, but that was a different workload). The profile variant
  `fp32_workers0` measures the Kaggle data cost directly, and `fp32_workers1` gives its
  host-wait share.

Most of the GPU work goes to padding: 74 % of the encoder positions are padding tokens,
masked in attention but still pushed through every FFN. This is a property of the repo config
(`sequence_length: 120`, fixed padding in `collate_fn_train`). Trimming each micro-batch to its
longest window would cut encoder positions to 78 % of now (attention scores to 65 %). That is
a code change in the collate path, not a setting. It is not proposed here; see section 8.

## 2. Dataloader workers (`num_workers`)

How the code assigns data:
- `assign_files_to_workers` (`src/data/loading/utils.py`) with
  `assign_all_files_per_worker: true` gives **every GPU rank all 175 training files**.
- `get_list_of_worker_files` (`src/data/loading/components/dataloading.py`) then gives
  **every dataloader worker all 175 files** as well.
- Each worker shuffles the file order with seed `global_rank × num_workers + worker_id`
  (`UnboundedSequenceIterable.setup`, `TFRecordIterator.shuffle`).
- Each worker streams the rows through a `tf.data` shuffle buffer of 128 rows. That buffer is
  seeded by `torch.initial_seed()`, which Lightning's `pl_worker_init_function` makes distinct
  per worker and rank (`seed_everything(seed, workers=True)` in `launcher_utils.py`).
- The stream is unbounded: at the end of the file list the worker reshuffles and continues.
- The collate's random window subsampling (`torch.randint` when a micro-batch has more than
  512 windows) also runs in the worker, on the worker's generator.
- The DataLoader takes micro-batches round-robin, so micro-batch *i* comes whole from worker
  *i mod k*.

What raising `num_workers` from 1 to k changes:
- **Nothing is dropped or reweighted.** Every worker cycles uniformly over all users, so each
  user's expected frequency per optimizer step is unchanged. Over a 5k-step run (2.56 M user
  draws, about 115 passes over 22,363 users) the per-user counts are balanced either way.
- **Users repeat within a pass.** The k streams are independent, so within one pass over the
  data a user is served up to k times, once per worker. Training is unbounded and counted in
  steps, so there is no epoch whose coverage this would break.
- **Order and window draws change.** Micro-batches arrive in a different order, and the random
  window subsampling draws differently. This acts like a different random stream (like
  another seed), so runs are not bit-identical to `num_workers=1`.
- **Validation and test are unaffected.** Those loaders split files across workers
  (`[worker_id::k]`), so every user is evaluated exactly once. Metrics are sums over users
  gathered from all workers.

**Answer:** raising `num_workers` is safe for the training distribution but not bit-identical.
At the measured data cost it would not speed anything up (data is about 15× faster than the
GPU here). It only matters if `fp32_workers0` on Kaggle shows a host share above roughly
10 %. Kaggle T4 sessions have few vCPUs, so the profile prints `os.cpu_count()`.

Pre-existing, unchanged by workers: one micro-batch holds users with nearby ids (e.g.
19328-19451 in one micro-batch of the DDP test below). This is because the shuffle works on
whole files (175) plus a 128-row buffer, not across the whole dataset.

## 3. Two T4s (Kaggle "GPU T4 x2"): DDP

Settings: `trainer.devices=2 trainer.strategy=ddp trainer.accumulate_grad_batches=8
trainer.val_check_interval=800`. `batch_size_per_device` (32) and `max_batch_size` (512)
stay per rank. These four overrides are `src/pilot/profiling.py` `DDP2`.

| setting | counted in | single T4 | 2 × T4 DDP | in optimizer steps |
|---|---|---|---|---|
| users per optimizer step | – | 32 × 16 × 1 = 512 | 32 × 8 × 2 = **512** | same |
| gradient | – | (1/16) Σ over 16 micro-batch means | DDP averages ranks: (1/2) Σ_r (1/8) Σ_8 = (1/16) Σ_16 | same weighting |
| `val_check_interval` | training batches **per rank** | 1600 | **800** | every 100 |
| `log_every_n_steps` 100 | optimizer steps | 100 | 100 | same |
| `max_steps` / `min_steps` / `SMOKE_STEPS` | optimizer steps | – | unchanged | same |
| early stopping patience 10 | validations | 10 | 10 | 1000 steps |
| ModelCheckpoint | at validation | – | unchanged | same |
| validation metrics | – | one device | val files split across ranks by size; `CustomMeanReductionMetric.compute` sums values and counts over ranks (`gather_all_tensors`) | same definition |
| early-stopping decision | – | – | Lightning reduces it across ranks (`reduce_boolean_decision`) | same |

**Verified here.** I ran a 2-rank DDP training of the real model on the real Beauty data on
CPU (gloo), with tiny batches: 4 users per micro-batch, accumulation 2, `val_check_interval`
4, 6 steps, 3 validation batches.
- It ran without the unused-parameter error.
- Both ranks validated at optimizer steps [2, 4, 6], i.e. every interval / accumulation.
- The two ranks received **disjoint users** in all 12 micro-batches. Their file orders differ
  (worker seed includes the rank) and so do their row-shuffle seeds (Lightning's worker seed
  includes the rank).
- The step arithmetic is the same as in `tests/pilot/test_oom_rule.py`.
- The profile variants' composed configs are checked in `tests/pilot/test_profiling.py`
  (`test_profile_variants_keep_the_training_math`): 512 users per step, validation every 100
  optimizer steps, and only run settings differing from the repo config.

**Not bit-identical:** each rank has its own data stream, and the all-reduce changes the
summation order. The distribution is the same.

**Needed before a full DDP run (not done; this is our code, not training math):**
`src/pilot/callbacks.py` `TrainTimer` sets `trainer.should_stop` from each rank's own clock.
Lightning does not synchronise that flag for custom callbacks. Ranks could disagree at the
deadline and hang. The fix is to reduce the decision with
`trainer.strategy.reduce_boolean_decision(stop, all=False)`, as EarlyStopping does, plus a
2-rank CPU test. Status writing is already rank-0 only. Evaluation stays on one device
(`eval_command`).

**Expected speedup (*projection*):**
- Training compute splits evenly.
- The gradient all-reduce is 13.2 M fp32 parameters, 53 MB, once per optimizer step; Lightning
  skips gradient sync on accumulating micro-batches. Over PCIe that is well under 0.1 s per
  step (*projection*).
- Validation splits too.
- Expect about **1.8-1.9×**. The profile variant `ddp2_fp32_workers1` measures it.
- Kaggle's weekly quota: check on the quota meter whether a T4 x2 hour costs the same as a
  single-T4 hour. The notebook already asks for "GPU T4 x2" and uses one GPU.

## 4. fp16 AMP (`trainer.precision=16-mixed`): estimate and equivalence test

**Estimate (*projection*):**
- Of the counted FLOPs, 100 % are matmul/bmm. On the T4 these move from fp32 CUDA cores
  (8.1 TFLOP/s peak) to fp16 tensor cores (65 TFLOP/s peak).
- Layer norms, dropout, ReLU and softmax are memory-bound and roughly halve in bytes.
- Master weights and the Adam step stay fp32 (13 M parameters, negligible time).
- Expected **2-3× per training step**, with activation memory roughly halved.
- Validation (beam search on 8-user batches, launch-bound) likely gains less than 1.5×.
- The profile variants `amp16_workers1` and `ddp2_amp16_workers1` measure the training part.

**Risks to check:**
1. **Overflow in the custom MLP.** The repo replaces T5's FFN with `T5MultiLayerFF`
   (`mlp_layers: 2`), which lacks HF T5's fp16 clamp. HF clamps because pretrained T5
   overflows in fp16. Our model is small and trained from scratch, but overflow must be
   counted.
2. **Skipped steps.** GradScaler skips optimizer steps with inf/NaN gradients.
3. **Validation runs under autocast too**, so the early-stopping metric itself is computed in
   mixed precision.

**Equivalence test (design; not run, not enabled; criteria to be fixed by the user before
running).** The criteria below are suggestions:
- **Runs.** Same commit, seed 2, repo config, one T4, `num_workers=1`.
  - A: `32-true`.
  - B: `16-mixed`.
  - C: `32-true` again (noise floor). GPU fp32 is not bit-deterministic: embedding backward
    uses atomics.
  - N = 500 optimizer steps each, i.e. 5 validations at steps 100-500. Cost (*projection*):
    A and C about 2.3 h each, B about 1 h.
- **Same data in all runs.** The data pipeline does not depend on precision, and the worker
  seeds come from `seed_everything`. A callback logs a hash of each micro-batch's user ids and
  window lengths, and the test first asserts that the hashes of A, B and C are identical. Any
  difference is then precision alone.
- **Logged per optimizer step:**
  - total loss and per-level loss (`per_hierarchy_losses`);
  - GradScaler scale and skipped steps (B);
  - count of non-finite activations in the encoder MLP (B);
  - at each validation: val/recall@5 (monitored), recall@10 and ndcg@10.
- **Pass criteria (suggested):**
  1. Data hashes identical.
  2. Loss: the 100-step moving average of B stays within 2 × the A-C gap (or within 1 %
     relative, whichever is larger) at every step ≥ 100. No drift: the mean of (B − A) over
     steps 300-500 lies within the spread of (C − A).
  3. Validation: at each of the 5 validations, |B − A| ≤ max(2 × |C − A|, 0.002) for
     recall@5, recall@10 and ndcg@10. Reference: one-sided sampling SE on 22,363 users at
     recall@10 ≈ 0.06 is about 0.0016.
  4. Numerical health: no NaN loss; skipped steps ≤ 1 % of steps.
  5. Decoupled inference check: evaluate the step-500 checkpoints of A and B with the same
     fp32 test evaluation (beam 10). They should differ by no more than A vs C.
- **On a pass:** adopt `16-mixed` for training and validation; test evaluation stays fp32
  (`eval_command`). Record it in DEVIATIONS.md. **On a fail:** stay fp32.

## 5. Step budget: how long did TIGER on Beauty train?

What the sources say (PDF text read directly):
- **TIGER paper** (Rajput et al. 2023, arXiv 2305.05065, implementation details): "We train
  this model for 200k steps for the 'Beauty' and 'Sports and Outdoors' dataset … We use a batch
  size of 256. The learning rate is 0.01 for the first 10k steps and then follows an inverse
  square root decay schedule." That is a fixed length, without early stopping.
- **GRID paper** (Ju et al. 2025, arXiv 2507.22224, Setup): "Generative models use Adam with LR
  5 × 10−4, weight decay 10−6, and batch size 256. We use sliding-window sampling, with early
  stopping after 10 validation intervals (100 steps each) without NDCG@10 improvement."
  - **Not reported:** the step at which training stopped.
  - The repo config instead monitors val/recall@5 and uses 32 × 16 = 512 users per device and
    step, with `devices: -1` (all visible GPUs) and `max_steps: 320000`. So the repo's
    effective batch depends on the GPU count. Ours is fixed at 512 users (one device).
- **NAU paper** (arXiv 2610.27232, Table 9): "Retrain (reference) 15,586 s" per Beauty run.
  "E is the median wall-clock time … on one H200 GPU".
  - **Not reported:** the number of steps or the stopping step.
  - The repo has no training logs (`git ls-files`).

**No source reports when Beauty training stopped.** A budget therefore has to come from
another anchor:
- **Windows seen (data-based anchor).** One of our optimizer steps trains on 16 × 416 = 6,660
  windows. TIGER's full schedule of 200k steps × 256 examples is 51.2 M examples, the same
  number of training windows as **about 7,700 of our optimizer steps** (taking one TIGER
  example = one window). Early stopping (patience 1,000 steps) adds 1,000 steps after the best
  validation.
- **NAU's 15,586 s on an H200 (*projection*, very uncertain).** Converting it needs the H200's
  sustained fp32 rate. At an assumed 20-35 TFLOP/s on our 42.7 TFLOP/step (TF32 is off by
  default), it corresponds to the order of 10^4 steps. This is only a sanity bound, not a
  number to plan with.

**Suggested budget:** plan for up to **10k optimizer steps** per run. Leave `max_steps`
unchanged: early stopping ends the run. Revise after the first full run's validation curve
(`run/csv/version_0/metrics.csv`).

## 6. Memory: is 15.14 GB reserved an OOM risk?

- **Peak allocated is near the worst case already.** The peak allocated in the smoke run was
  10.16 GB (9.46 GiB) over 300 × 16 = 4,800 micro-batches, including 3 validations
  (`max_memory_allocated` is reset at fit start). All windows are padded to 120 tokens, so
  training memory per micro-batch depends only on the window count. `max_batch_size` caps that
  count at 512. In 200 sampled micro-batches, 1 % had ≥ 508 windows (max 510). Over 4,800
  micro-batches the smoke run almost surely met ≥ 508, so its peak is within about 1 % of the
  worst case (512/508). Full training draws from the same distribution: **no larger shape
  occurs later.** The profile measures the worst case directly: one forward + backward on
  the longest windows tiled to 512 rows.
- **Reserved is cache, not demand.** 15.14 GB reserved is PyTorch's caching allocator. When
  `cudaMalloc` fails, the allocator frees its unused cached blocks and retries before it raises
  OOM, so high "reserved" alone is not an OOM. The remaining risk is fragmentation from varying
  shapes (297-512 windows per micro-batch, plus validation shapes). Available mitigation (no
  math change; needs the user's OK): `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- **Validation is small.** It uses batches of 8 users with at most 21 items, and beam search
  over 10 beams × 4 tokens. That is far below training memory, and it is already inside the
  measured peak.
- **Resume, DDP and AMP.**
  - The optimizer state is the same size after a resume.
  - DDP keeps the same per-GPU micro-batch, plus gradient buckets (about 2 × 53 MB).
  - AMP roughly halves activation memory.
  - The pre-registered OOM rule stays the fallback.

**Answer:** low risk for full training and validation at the current settings; the profile's
worst-case pass checks it.

## 7. How to measure on Kaggle (`MODE = "profile"`)

01_train has a third mode, measurement only:
- Each variant is a throwaway training of `PROFILE_STEPS` (8) optimizer steps without
  validation. The first 2 steps are warm-up.
- Variants: `fp32_workers1` (repo config), `fp32_workers0`, `fp32_workers2`,
  `amp16_workers1`, and on T4 x2 also `ddp2_fp32_workers1` and `ddp2_amp16_workers1`.
- `src/pilot/profiling.py` `StepProfiler` records per micro-batch:
  - host wait (dataloader + host-to-device copy);
  - device time (training step + backward + optimizer step, bracketed by
    `cuda.synchronize`);
  - windows and peak memory;
  - one worst-case micro-batch (512 windows).
- Output: `profile_report.json`, a table, and one SUMMARY line per variant with seconds per
  step, speedup, host share, peak and worst-case memory, and projected hours (validation at the
  smoke run's 164 s, not scaled: a conservative assumption).

Steps on Kaggle:
1. Accelerator **GPU T4 x2**, Internet on.
2. Attach the 00_prepare output as before.
3. Set `MODE = "profile"`, then Run All.
4. Expected GPU time (*projection*) is about 25-40 min: four single-GPU variants at about
   2-4 min each plus start-up, then two DDP variants.

## 8. Recommended plan

1. **Run `MODE = "profile"` on T4 x2.** It replaces this document's projections with
   measurements: data share, AMP and DDP speedups, worst-case memory.
2. **DDP on 2 × T4** (`DDP2` overrides). It preserves the math and has the best certainty.
   Before the first full run: the `TrainTimer` stop-sync fix and a 2-rank CPU test (section 3).
   Then record it in DEVIATIONS.md. *User decision.*
3. **fp16 AMP**, only if the equivalence test (section 4) passes criteria fixed in advance.
   *User decision.*
4. **Not proposed now:**
   - more dataloader workers, unless the profile shows a host share > 10 %;
   - `torch.compile` (`model.compile` exists, default false; window counts vary per
     micro-batch, so dynamic shapes);
   - trimming padding per micro-batch (a code change in the collate path; same outputs for real
     tokens only if padding is strictly trailing, which needs checking; would need the same
     equivalence test);
   - a larger validation batch (`val_dataloader_config…batch_size_per_device` 8). Validation
     is 164 s per 100 steps (10 % of time now, about 15-25 % after DDP + AMP). Per-user metrics
     would not change by definition, only float rounding in the early-stopping metric. Worth
     profiling later.

**Hours per full run** (*projection*: smoke rates × assumed speedups, one validation per 100
steps; test evaluation not included):

| setting | assumed speedup (train / validation) | 5k steps | 8k steps | 10k steps |
|---|---|---|---|---|
| now: 1 × T4 fp32 | 1 / 1 | 22.7 h | 36.3 h | 45.4 h |
| 2 × T4 DDP fp32 | 1.85 / 2 | 12.2 h | 19.5 h | 24.4 h |
| 1 × T4 AMP | 2-3 / 1 | 9.1-12.5 h | 14.5-20.0 h | 18.2-25.0 h |
| 2 × T4 DDP + AMP | 3.7-5.6 / 2 | 4.8-6.7 h | 7.7-10.7 h | 9.6-13.3 h |

Two full runs are needed (clean and poisoned), plus evaluation. Only DDP + AMP fits both into
one 30 GPU-h week at 8-10k steps, and only if a T4 x2 hour is billed like a single-T4 hour.
With DDP alone, each run takes 1-2 Kaggle sessions per 5k steps (9 h limit) and the two runs
span two weeks.
