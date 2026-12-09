# PLAN — Pilot: code-level loss trajectories for poisoning detection (TIGER, Beauty)

Status: **read-only analysis, no code changed.** I have run nothing that touches data or a GPU.
This container has no GPU, no `torch`, Python 3.13 (the repo pins 3.10), and the dataset
host (Google Drive) and Hugging Face are blocked by the network policy (see §f). Every number
below comes from reading the source. Nothing has been measured.

Line numbers refer to the commit this file was added in.

---

## a. Exact commands

All commands run from the repository root. `D=src/data/amazon_data/beauty`.

**Single-GPU overrides.** The repo defaults assume multi-GPU DDP:
`configs/experiment/tiger_train_flat.yaml:334` (`devices: -1`), `:344` (`strategy: ddp`),
`:345` (`sync_batchnorm: true`); `rkmeans_train_flat.yaml:198,207-209` (explicit `DDPStrategy`).
Every train/eval call below therefore gets
`trainer.devices=1 trainer.strategy=auto trainer.sync_batchnorm=false`.
`scripts/pipeline/evaluate.sh:22` already does this. `train_rec.sh` forwards extra overrides
(`"${@:5}"`, line 17). `train_sid.sh` forwards them only to the quantizer *training* call
(line 20), not to its inference call (lines 24-27). So the semantic-ID step is written out
below as direct python calls.

### a1. Item embeddings (flan-t5-xl, fp32)
```bash
bash scripts/pipeline/embed_items.sh $D outputs/beauty_emb.pt
```
= `python -m src.inference experiment=sem_embeds_inference_flat data_dir=$D ...` followed by
`python -m scripts.merge_predictions embeddings ...` (`embed_items.sh:11-17`).
Needs Hugging Face access to download `google/flan-t5-xl` (`sem_embeds_inference_flat.yaml:3`).
Precision is `32` (`:58`), so it is safe on P100 and T4.

### a2. Semantic IDs: RQ-KMeans, 3 levels x 256 codes, plus a de-duplication digit
```bash
RUN=outputs/sid/beauty_rkmeans
python -m src.train experiment=rkmeans_train_flat data_dir=$D \
  "embedding_path='outputs/beauty_emb.pt'" embedding_dim=2048 num_hierarchies=3 codebook_width=256 \
  trainer.devices=1 trainer.strategy=auto trainer.sync_batchnorm=false \
  hydra.run.dir=$RUN/train callbacks.model_checkpoint.dirpath=$RUN/train/checkpoints
CKPT=$(ls -t $RUN/train/checkpoints/*.ckpt | head -1)
mkdir -p $RUN/infer/pickle
python -m src.inference experiment=rkmeans_inference_flat data_dir=$D \
  "embedding_path='outputs/beauty_emb.pt'" embedding_dim=2048 num_hierarchies=3 codebook_width=256 \
  "ckpt_path='$CKPT'" trainer.devices=1 hydra.run.dir=$RUN/infer \
  callbacks.pickle_writer.should_merge_files_on_main=false
python -m scripts.merge_predictions sids $RUN/infer/pickle outputs/beauty_sid.pt
```
This is the same as `scripts/pipeline/train_sid.sh:18-29`.
**Open issue:** both RQ-KMeans configs use `precision: bf16-mixed`
(`rkmeans_train_flat.yaml:200`, `rkmeans_inference_flat.yaml:88`). P100 has no bf16. A T4
has no native bf16 either. See §g/§h; a `trainer.precision=32` override may be needed.
Output: `outputs/beauty_sid.pt`, a `[4, N_items]` long tensor (3 codes plus a de-dup digit,
`scripts/merge_predictions.py:37-48`).

### a3. Clean TIGER training (seed 2)
```bash
bash scripts/pipeline/train_rec.sh $D outputs/beauty_sid.pt outputs/rec_clean 2 \
  trainer.devices=1 trainer.strategy=auto trainer.sync_batchnorm=false
```
= `python -m src.train experiment=tiger_train_flat data_dir=$D semantic_id_path=... num_hierarchies=4 seed=2 hydra.run.dir=outputs/rec_clean ...`
(`train_rec.sh:15-17`). With `test: true` (`tiger_train_flat.yaml:17`), `src/train.py:60-81`
tests the best checkpoint at the end.

### a4. 1 % bandwagon poisoned dataset (seed 2)
```bash
bash scripts/pipeline/poison.sh $D outputs/beauty_spam_<strategy> <strategy> 2
```
`<strategy>` is `unpopular` (script default, `poison.sh:11`), `mid` (README example) or `popular`.
**CLAUDE.md does not fix this. I need your choice (see §h, Q3).**
Fixed in `poison.sh:14-20`: `--method bandwagon --attack bandwagon --poisoning_ratio 0.01
--n_target_items 1 --placement sprinkled --p_two_targets 0.119 --seed 2`.
The script then also runs `split_forget_retain` (lines 22-23). We do not need that split, but
it does no harm.

### a5. Poisoned TIGER training (seed 2)
```bash
bash scripts/pipeline/train_rec.sh outputs/beauty_spam_<strategy> outputs/beauty_sid.pt outputs/rec_poisoned 2 \
  trainer.devices=1 trainer.strategy=auto trainer.sync_batchnorm=false
```
The semantic IDs are the clean ones. Poisoning adds no items, so the ID table is unchanged.

### a6. Evaluation of any checkpoint on the clean test split
```bash
bash scripts/pipeline/evaluate.sh outputs/rec_clean/checkpoints/<best>.ckpt $D outputs/beauty_sid.pt outputs/eval_clean
bash scripts/pipeline/evaluate.sh outputs/rec_poisoned/checkpoints/<best>.ckpt $D outputs/beauty_sid.pt outputs/eval_poisoned \
  outputs/beauty_spam_<strategy>/forget_manifest.json
```
→ `scripts/eval_ckpt_on_test.py` (`trainer.test(ckpt_path=...)`, lines 99-116). Metrics land in
`<out>/csv/version_0/metrics.csv` as `test/recall@{5,10}` and `test/ndcg@{5,10}`, plus SH/ASI@k
when a manifest is given. Beam width and constraint flags must be appended here as well;
see §e.

### a7. Resume after a Kaggle session ends
```bash
bash scripts/pipeline/train_rec.sh <data> outputs/beauty_sid.pt outputs/rec_clean 2 \
  trainer.devices=1 trainer.strategy=auto trainer.sync_batchnorm=false \
  "ckpt_path='outputs/rec_clean/checkpoints/last.ckpt'"
```
Use the **same** `hydra.run.dir` (the 3rd argument), so checkpoints, the CSV log and metadata
continue in place. See §d.

---

## b. Per-token cross-entropy, code levels, and user_id

### Where the loss is computed
- `training_step`: `src/models/modules/huggingface/transformer_base_module.py:72-114` calls
  `self.model_step(...)` (line 92) and logs `train/loss`. Optimization is Lightning-automatic
  (`training_loop_function` is unset for TIGER).
- `model_step`: `src/models/modules/semantic_id/tiger_generation_model.py:2133-2186`.
  - Labels: `fut_ids = label.reshape(B, -1)` gives shape **[B, 4]** (lines 2158-2161).
  - The decoder runs teacher-forced with a BOS token prepended
    (`decoder_forward_pass`, 1885-1968; BOS concat at 1931-1940). `model_output[:, :-1]`
    has shape [B, 4, d_model] (line 2175).
  - For each level h in 0..3: `logits_h = self.decoder.decoder_mlp[h](model_output[:, h])`
    gives [B, 256]. `loss += self.loss_function(logits_h, fut_ids[:, h])` (2178-2185).
  - `loss_function` is `torch.nn.CrossEntropyLoss()` with the default `reduction='mean'`
    (`tiger_train_flat.yaml:361-363`).
  - **The optimized loss is therefore Σ_h mean_batch CE_h**: a sum over the 4 levels of
    per-level batch means. "Mean reduction" in CLAUDE.md holds per level. The instrumentation
    must leave this exact expression alone.
- `per_hierarchy_losses` (2188-2222) already returns the 4 per-level batch-mean losses, but
  it runs its own forward pass. It is not usable for logging without a second forward pass.

**Per-token, per-sequence CE (planned instrumentation, not written yet):**
inside `model_step`, after line 2181, compute
`F.cross_entropy(logits_h.detach(), fut_ids[:, h].long(), reduction='none')` under
`torch.no_grad()`. This gives a [B] vector for each h, so [B, 4] per batch, with no extra
forward pass. The values are numerically identical to what the mean-reduced loss averages.
Note the dropout caveat in §b-design.

### Level mapping
`fut_ids[:, h]` for h = 0, 1, 2 are the RQ-KMeans codes for level 1, 2, 3. h = 3 is the
**de-duplication (collision) digit**:
- It is appended by `deduplicate_rows_in_tensor` (`src/utils/tensor_utils.py:125-170`):
  0 for unique code triples, 1..N for the N items that share a triple.
- `num_hierarchies=4` (`train_rec.sh:16`).
- Each level has its own output head `decoder_mlp[h]` with 256 outputs
  (`tiger_generation_model.py:599-612`). The 256 comes from `codebooks.max()+1`
  (lines 567-571), because `num_embeddings_per_hierarchy` is not set in the config.
- Input embeddings share one table with per-level offsets h·256 (`_add_repeating_offset_to_rows`,
  174-212; table size 4·256, lines 638-641).

### user_id per sample
- `user_id` is kept as a feature (`tiger_train_flat.yaml:41-46`, `keep_user_id: true` at :53/:110).
- `collate_with_sid_causal_duplicate` copies each row's `user_id` to every window built from
  that row (`src/data/loading/components/collate_functions.py:104-106`).
- `collate_fn_train` pads it to `[B, 120]` with -1 (lines 242-251).
- In `model_step` it is available as `model_input.transformed_sequences["user_id"][:, 0]`.
  The same `[:, 0]` convention is used at `tiger_generation_model.py:1850` and `:455-456`.
- TIGER does not use it as a model input: `num_user_bins: null` (`tiger_train_flat.yaml:244`),
  so `user_embedding` is None (lines 644-651).

### How training samples are built (sliding windows)
1. **One TFRecord row = one user.** The stream is read row by row (`iterate_per_row: true`).
   `sequence_data` holds item ids, which are mapped to a flattened semantic-ID token sequence:
   `map_sparse_id_to_semantic_id`, `src/data/loading/components/pre_processing.py:138-167`,
   giving 4 tokens per item.
2. A batch takes **32 rows** (`batch_size_per_device: 32`, yaml:87).
3. `collate_with_sid_causal_duplicate` (`collate_functions.py:20-116`) enumerates **every
   contiguous window of ≥ 2 items** of every row. For a row with n items that is
   n(n-1)/2 windows (lines 67-78, 91-107).
4. If the batch has more than `max_batch_size = 512` windows (yaml:104), it **draws 512 indices
   uniformly with replacement** using `torch.randint` (lines 80-85). Duplicate indices collapse,
   so a batch has ≤ 512 distinct windows.
5. `pad_or_trim_sequence` keeps the **last** 120 tokens (30 items) (`src/data/loading/utils.py:85-116`).
   `NextKTokenMasking(next_k=4)` (`label_function.py:103-196`) then makes the **last item of
   each window** the target (its 4 tokens) and the earlier items the encoder input.
   `masking_token = padding_token = -1` (yaml:92, 94).

Consequences for per-user trajectories:
- A user with n training items has n-1 distinct target items (items 2..n). Each target is seen
  with several left-contexts.
- Users are represented in proportion to n(n-1)/2, so long histories dominate.
- Spam users have length ≈ 0.8 × mean, min 4 (`bandwagon.py:312-325`).
- Which windows a user gets in a given step is random.

### Design decision needed (Q1)
A per-user trajectory needs a defined "loss of user u at checkpoint t". Two options:

- **(A) Recommended: offline scoring of saved checkpoints.**
  - Save a model snapshot every K optimizer steps (an extra `ModelCheckpoint`,
    `every_n_train_steps=K`, `save_top_k=-1`, off by default).
  - Score each snapshot afterwards: a separate no-grad, `model.eval()` pass over **all
    training rows** with a **deterministic** window set per user (for example all n-1
    "full-prefix → next item" windows, or all n(n-1)/2).
  - Average the per-level CE over each user's windows to get `[num_users, num_ckpts, 4]`.
  - Training is untouched: zero changes to `model_step`.
  - It is deterministic, with no dropout noise (dropout 0.15 is active in training mode, yaml:210/232).
  - Cost: one extra forward pass over the training set per snapshot.
- **(B) Online logging inside `model_step`.**
  - Per-sample `reduction='none'` CE under `no_grad`/`detach`, accumulated per `user_id`
    over each interval of K steps.
  - Cheapest, but noisy: random window subsets, dropout on, and the model changes within
    the interval.
  - Some users may get no windows in a short interval.

My recommendation is A, optionally with B as a cheap extra signal. **Please choose.**

---

## c. Fake users after poisoning and the is_fake labels

- `bandwagon.main` (`src/data/poisoning/bandwagon.py:790-1160`) scans the clean training shards
  for `n_clean_users` and `max_user_id` (lines 864-872).
- It adds `sessions_to_add = ceil(0.01 · n_clean / 0.99)` fake users (880-882). For 22,363
  clean users that is **226**, 1 % of the poisoned total.
- Fake user i gets **`user_id = max_clean_user_id + 1 + i`** (line 1020): fresh, contiguous ids
  above every real id.
- Each fake user is **one row with the same schema** (`user_id`, `sequence_data`; other
  features left empty, lines 16-20, 667-730), written to separate shards
  `training/data_spam_*.tfrecord.gz`.
- Clean shards are copied verbatim (1058-1069). `evaluation/`, `testing/` and `items/` are
  copied unchanged, and the script checks that no spam shards land there (1071-1090).
  So fake users are **training-only**, as CLAUDE.md requires.
- Sequences use `placement=sprinkled`: filler items drawn from the **top-20 % popular** items
  (`_filler_pool`, 292-304; bins at 247-263), with 1 target item (2 with p = 0.119) at
  random positions in [0.2L, 0.9L) (344-384).
- **Labels:** `<out_dir>/forget_manifest.json` holds `spam_user_ids` (the exact list),
  `max_clean_user_id`, `first_spam_user_id`, `last_spam_user_id`, `target_items` and
  `n_spam_users` (1092-1157). So `is_fake(u) = u in manifest["spam_user_ids"]`
  (equivalently `u > max_clean_user_id`). `labels.csv` will be written from the manifest
  and cross-checked against both rules.

---

## d. Checkpointing and resume support

- `ModelCheckpoint` (`tiger_train_flat.yaml:284-299`):
  - `save_last: true` writes `last.ckpt`.
  - `save_top_k: 1` keeps the best by `val/recall@5` (mode max).
  - Saving happens **at each validation only** (`every_n_*: null`,
    `save_on_train_epoch_end: false`).
  - Validation runs every `val_check_interval: 1600` training **batches** (yaml:339). With
    `accumulate_grad_batches: 16` (yaml:341), that is every **100 optimizer steps**, so
    `last.ckpt` is at most about 100 optimizer steps old.
  - Full state is saved (`save_weights_only: false`): optimizer, global_step, loop and
    callback state.
- `EarlyStopping` on `val/recall@5`, `patience: 10` validations (yaml:300-311), i.e. it stops
  after 1,000 optimizer steps without improvement. Its state is restored on resume.
- `RngStateCallback` (`src/utils/rng_state_callback.py`) saves and restores the python,
  numpy, torch and CUDA RNG states in each checkpoint.
- **Resume:** `src/train.py:53-57` passes `cfg.ckpt_path` to `trainer.fit(...)`. Passing
  `ckpt_path=<run>/checkpoints/last.ckpt` does a full Lightning resume.
- `LocalJobLauncher` (`src/utils/restart_job.py:284-346`) re-launches the command as a
  subprocess up to 3 times after a crash. On a retry, `update_cfg_with_most_recent_checkpoint_path`
  (`src/utils/launcher_utils.py:81-105`) picks the newest `.ckpt` automatically. This does
  **not** help across Kaggle sessions (the restart counter is 0 in a new session), so pass
  `ckpt_path` explicitly.
- **Caveat:** the training stream cannot seek (`UnboundedSequenceIterable`,
  `src/data/loading/components/dataloading.py:85-163`; noted at `rng_state_callback.py:5-6`).
  A resumed run is reproducible but **not identical** to an uninterrupted run, because data
  order restarts from the beginning of the stream.
- **Kaggle specifics** (I have not tested this; it is not code in the repo): `/kaggle/working`
  is kept only as the notebook's output. To resume, attach the previous output (the run dir
  with `checkpoints/last.ckpt`) as an input and copy it back to the same `hydra.run.dir`
  before calling a7.
- `max_epochs: 10` (yaml:332) is effectively unused. The training stream is infinite and
  restarts itself (dataloading.py:140-159), so Lightning stays in epoch 0. Training ends at
  `max_steps: 320000` (yaml:331) or at early stopping. "Epochs" in `run_meta.json` will
  therefore be computed as (rows consumed / number of training rows).

---

## e. Beam width and constrained decoding

- **Beam width:** `top_k_for_generation` is **not set** in `tiger_train_flat.yaml`, so the
  constructor default **10** applies (`tiger_generation_model.py:534`).
  `tiger_inference_flat.yaml:71` also sets 10.
  - Evaluation goes through `evaluate.sh`, which uses `experiment=tiger_train_flat`, so the
    width is **10**.
  - Recall@10 and NDCG@10 are computed over exactly the 10 beams: the evaluator ranks the beam
    candidates by marginal probability (`src/components/eval_metrics.py:550-586`, 89-139).
  - It is configurable via `+model.top_k_for_generation=20`. The `+` is needed because the key
    is absent from the YAML.
- **Constrained decoding:** `should_check_prefix` defaults to **False** (`tiger_generation_model.py:545`)
  and is not set in any config. **Decoding is therefore unconstrained by default.**
  - The constraint code exists: `_check_valid_prefix` (214-261) and its use in
    `_beam_search_one_step` (291-319). When enabled, it masks every next-token logit that
    would create a prefix not present in the codebook, across all 4 levels including the
    de-dup digit.
  - Enable it with `+model.should_check_prefix=true`.
  - Without the constraint, invalid IDs can be generated. They simply never match a label,
    so they count as misses.
- CLAUDE.md asks for "constrained beam search, beam 20 if configurable". **Both differ from the
  repo default. See Q2.**

---

## f. Beauty data: download and preparation

- **Expected layout** (README "Data Preparation"): `src/data/amazon_data/beauty/{training,evaluation,testing,items}/`
  with GZIP TFRecord shards (`TFRecordIterator`, `src/data/loading/components/iterators.py:155-176`).
  `src/data/amazon_data/` is git-ignored and **absent from this checkout**.
- The repo has **no download or preprocessing script**. It points to GRID's preprocessed
  P5 data: GRID README → Google Drive file id `1B5_q_MT3GYxmHLrMK0-lAqgpbAuikKEz`.
- **Folder names:** GRID's README shows `train/ validation/ test/`, while this repo's configs
  read `training/ evaluation/ testing/` (`tiger_train_flat.yaml:80,143,173`). I have not seen
  the archive's contents. If its names differ, symlinks are needed.
- **Split semantics:** by GRID/P5 convention, training is the history without the last 2 items,
  evaluation is without the last 1, and testing is the full sequence, with the last item as label.
  I could not verify this without the data. It will be checked on Kaggle when printing counts.
- **This environment cannot download it:** a request to `drive.usercontent.google.com`
  returned `403 (agent proxy: no rule or network setting allows this host)`. `drive.google.com`
  and `huggingface.co` were also unreachable. `pypi.org` is reachable. Download on Kaggle with
  internet enabled, for example:
  ```bash
  pip install gdown && gdown 1B5_q_MT3GYxmHLrMK0-lAqgpbAuikKEz -O grid_data.zip   # then unzip into src/data/amazon_data/
  ```
  Or upload it once as a Kaggle Dataset and symlink it.
- Counts (users, items, interactions) will be printed on Kaggle from the TFRecords (Step 1 of
  the pilot). `bandwagon.py:873-878` already prints users, unique items and sequence-length
  stats for the training split.

---

## g. Dependencies and Kaggle risks

- `requirements.txt` was produced by pip-compile for **Python 3.10** with the **cu124** PyTorch
  index. Key pins: `torch==2.6.0+cu124`, `lightning==2.5.0`, `transformers==4.47.0`,
  `torchmetrics==1.0.3`, `hydra-core==1.3.2`, `tensorflow-cpu==2.18.0`, `numpy==2.0.2`.
- It also pins heavy packages that are **not imported** by the code paths we use:
  `torchrec`, `fbgemm-gpu==1.1.0+cu124` (only on the PyTorch index), `deepspeed`,
  `bitsandbytes`, `dvc`, `optuna`, `wandb` (imported lazily in `src/utils/logging_utils.py:34,55`),
  and `flash-attn` (marked unsafe).
  - `pip install -r requirements.txt` on Kaggle is slow and likely to fail on the `+cu124` pins.
  - **Plan:** a minimal Kaggle install. Keep Kaggle's preinstalled torch if it is ≥ 2.4 and has
    CUDA. Pin `lightning==2.5.0 transformers==4.47.0 torchmetrics==1.0.3 hydra-core==1.3.2
    hydra-colorlog==1.2.0 rootutils rich`.
  - `transformers` must stay pinned: the beam search uses `EncoderDecoderCache`/`DynamicCache`
    and `reorder_cache` (tiger_generation_model.py:11, 368-371, 403), whose API changes
    between versions.
  - The exact list will be tested on Kaggle.
- **Imports that must be present:**
  - `tensorflow` for TFRecord reading (`iterators.py:13-16`, which hides TF's GPU). Kaggle's
    preinstalled `tensorflow` is fine.
  - `google.cloud.bigquery`, imported at module level by `src/utils/inference_utils.py:10`,
    so it is needed for `src.inference` (embeddings and SIDs).
  - `pyarrow`, `fsspec`, `psutil` and `pandas`.
- **Python version:** Kaggle's image runs **Python 3.13** (seen on the Kaggle T4 run of
  `pytest tests/pilot`; earlier assumed 3.11).
  There is nothing 3.10-specific in the code that I saw. This container is 3.13 with no torch,
  so I cannot run the pipeline here at all.
- **P100 (sm_60):**
  - **No bf16.** The RQ-KMeans train and inference configs use `bf16-mixed`
    (rkmeans_train_flat.yaml:200, rkmeans_inference_flat.yaml:88), and so does the generic
    `configs/trainer/default.yaml:16`. Lightning will refuse bf16 or it will fail, so
    `trainer.precision=32` is needed for the SID step.
  - TIGER itself uses `32-true` (tiger_train_flat.yaml:336), so TIGER is fine.
  - Newer PyTorch wheels dropped Pascal support. Check with
    `python -c "import torch; print(torch.__version__, torch.cuda.get_arch_list())"`.
    `sm_60` must be in the list.
- **T4 (sm_75):** no native bf16. Whether `bf16-mixed` runs (emulated) depends on the torch
  version. `trainer.precision=32` is the safe choice for the SID step.
- **flan-t5-xl embedding pass:** fp32 encoder. It should fit in 16 GB, but this is unverified.
  It needs internet to download from Hugging Face, or an attached Kaggle model.
- **Runtime:** unknown until measured.
  - Each validation runs beam search over all evaluation users (batch 8, yaml:150) every
    100 optimizer steps. With constrained decoding the prefix check adds cost
    (`_check_valid_prefix` compares against all ~12k codebook rows per step).
  - I will measure steps per second and validation time in a short smoke run on Kaggle before
    committing to full runs. This is why resume (§d) matters.
- **`.gitignore` gotcha:** the last lines of `.gitignore` are bare `loading`, `poisoning` and
  `unlearning`. They ignore **any new file under `src/data/loading/`, `src/data/poisoning/`
  or `.../unlearning/`**. Existing files are tracked only because they were force-added.
  New pilot code will go in new paths, for example `src/pilot/` and `tests/pilot/`, to avoid
  this, unless you prefer that I edit `.gitignore`.

---

## h. Conflicts between the repo and CLAUDE.md, and open questions

| # | Topic | Repo | CLAUDE.md | Proposed |
|---|---|---|---|---|
| 1 | Beam width | 10 (default, `tiger_generation_model.py:534`) | "default 20 if configurable" | Configurable: `+model.top_k_for_generation=20` at eval. **Q2** |
| 2 | Constrained decoding | **off** (`should_check_prefix=False`, :545) | "constrained beam search" | `+model.should_check_prefix=true` at eval, and in validation during training? **Q2** |
| 3 | Spam target strategy | `poison.sh` default `unpopular`; README example `mid` | not specified | **Q3** |
| 4 | Seed | TIGER `seed: 2` ✓ (yaml:19); poisoning seed 2 ✓; **RQ-KMeans `seed: 42`** (`rkmeans_train_flat.yaml:16`) | "seed 2 for everything" | Pass `seed=2` to the RQ-KMeans step? This changes the semantic IDs relative to the repo default. **Q4** |
| 5 | Precision of the SID step | `bf16-mixed` | (single T4/P100 GPU) | `trainer.precision=32` for RQ-KMeans train and inference. **Q4** |
| 6 | Devices | `devices: -1`, DDP, sync BN | `trainer.devices=1` | Override as in §a. No conflict once overridden. |
| 7 | Poison ratio | `ceil(0.01·n/0.99)` → 226 fake users for n = 22,363 | ~224-226 | Consistent ✓ |
| 8 | Tokenizer | RQ-KMeans 3×256 + de-dup digit (`num_hierarchies=4`) | same + collision code | Consistent ✓. The collision digit is level 4 in the trajectories. |
| 9 | Loss reduction | Σ over 4 levels of per-level mean CE | "mean reduction" | Consistent per level. Keep it exactly. |
| 10 | Folder names | configs read `training/evaluation/testing` | — | GRID's README says `train/validation/test`. Verify after download and symlink if needed. |
| 11 | `tiger_inference_flat.yaml` | sets `pkm_layers: decoder [0,1]` (:57-59), unlike training (`pkm_layers: null`, train yaml:257) | — | Not used by our pipeline (evaluation uses `tiger_train_flat`). Do not use it. |
| 12 | "epochs" | stream is infinite, Lightning epoch stays 0 | `run_meta.json` wants epochs | Report the derived epoch count (rows consumed / training rows). |
| 13 | Trajectory definition | — | `[num_train_users, num_checkpoints, num_levels]` | Online vs. offline scoring. **Q1** (§b) |

### Questions for you
- **Q1.** Should trajectories come from **(A) offline scoring of snapshots** (recommended) or
  **(B) online per-batch logging**, or both?
  - For A: which deterministic window set per user? All n-1 "full prefix → next item" windows
    (recommended), or all n(n-1)/2?
  - At what snapshot interval K in optimizer steps? I suggest deciding after the smoke run;
    ~20-40 snapshots over the run.
- **Q2.** For the gate and all reported metrics, use **beam 20 + constrained decoding**
  (CLAUDE.md wording), or the **repo default (beam 10, unconstrained)**?
  - Should validation during training (used for early stopping and best-checkpoint selection)
    also use the same setting? It is slower if constrained. I suggest leaving validation at
    the repo default and applying CLAUDE.md's setting only to the final test evaluation.
- **Q3.** Which spam target popularity bin: `unpopular`, `mid` or `popular`?
- **Q4.** For the semantic-ID step, may I override `trainer.precision=32` (required on P100) and
  `seed=2` (CLAUDE.md), knowing both deviate from the repo's semantic-ID defaults?
- **Q5.** Should new code go in `src/pilot/` and `tests/pilot/` (avoids the `.gitignore` issue
  in §g)?

---

## Next steps after your answers (nothing done yet)
1. Kaggle notebook cell list: minimal install, data download and layout check, count printout,
   GPU/arch/bf16 check.
2. Hydra-flagged instrumentation (off by default) and pytest tests on toy tensors.
3. Clean run, then the reproduction gate. Stop if it fails.
4. Poisoned run with labels and trajectories, then AUROC.

---

## Decisions (answered) and implemented pilot tooling

Decisions are recorded in CLAUDE.md: Q1 = A only, Q2 = repo default decoding for the gate and
validation plus a secondary beam-20 constrained evaluation, Q3 = unpopular, Q4 = precision 32
for RQ-KMeans with seed 42, Q5 = `src/pilot/` and `tests/pilot/`, target GPU = Kaggle T4.

New code. No existing file is modified. Everything is off unless enabled by the flags below.

| File | Purpose |
|---|---|
| `src/pilot/callbacks.py` | `PilotSnapshotCheckpoint` (weights-only, every K optimizer steps, `save_top_k=-1`, separate dir) and `PilotRunMetaCallback` (`run_meta.json`, metrics file) |
| `src/pilot/windows.py` | deterministic n-1 "full prefix -> next item" windows, built exactly like `collate_fn_train` + `NextKTokenMasking`, including the 120-token left trim |
| `src/pilot/scoring.py` | per-level CE (`reduction='none'`), per-user aggregation, eval + no_grad scoring |
| `src/pilot/score_snapshots.py` | Hydra entry point: scores every snapshot and writes `loss_traj.npz` (+ `labels.csv`, `score_meta.json`) |
| `src/pilot/labels.py` | `is_fake` from `forget_manifest.json`, cross-checked with `user_id > max_clean_user_id` |
| `src/pilot/data.py` | TFRecord reader and dataset counts (`python -m src.pilot.data <data_dir> --semantic_id_path <sids.pt>`) |
| `src/pilot/traj_io.py`, `run_info.py` | npz I/O with shape checks; git/env info |
| `configs/callbacks/pilot_snapshot.yaml`, `pilot_run_meta.yaml`, `configs/pilot_score.yaml` | Hydra configs |

### Commands (Kaggle T4; `D`, `SID` as in §a)
```bash
python -m pytest tests/pilot -q
python -m src.pilot.data $D --semantic_id_path $SID          # print dataset counts
```
Training with snapshots and run_meta. The same command is used for a resume, with the same
`hydra.run.dir` and `ckpt_path`:
```bash
python -m src.train experiment=tiger_train_flat data_dir=$D "semantic_id_path='$SID'" num_hierarchies=4 seed=2 \
  trainer.devices=1 trainer.strategy=auto trainer.sync_batchnorm=false hydra.run.dir=outputs/rec_clean \
  +callbacks@callbacks.pilot_snapshot=pilot_snapshot callbacks.pilot_snapshot.every_n_train_steps=<K> \
  +callbacks@callbacks.pilot_run_meta=pilot_run_meta callbacks.pilot_run_meta.out_dir=outputs/pilot/clean \
  [ckpt_path=outputs/rec_clean/checkpoints/last.ckpt]
```
Secondary evaluation (beam 20, constrained) of the final checkpoint:
```bash
python -m scripts.eval_ckpt_on_test experiment=tiger_train_flat data_dir=$D "semantic_id_path='$SID'" \
  "ckpt_path='<best.ckpt>'" num_hierarchies=4 seed=2 train=False test=True \
  trainer.devices=1 trainer.strategy=auto trainer.sync_batchnorm=false trainer.num_nodes=1 \
  trainer.deterministic=true callbacks.model_checkpoint=null callbacks.early_stopping=null \
  +model.top_k_for_generation=20 +model.should_check_prefix=true hydra.run.dir=outputs/eval_clean_beam20c \
  +callbacks@callbacks.pilot_run_meta=pilot_run_meta callbacks.pilot_run_meta.out_dir=outputs/pilot/clean \
  callbacks.pilot_run_meta.metrics_filename=metrics_beam20_constrained.json
```
Offline scoring. Add `pilot.write_labels=true` for the poisoned run:
```bash
python -m src.pilot.score_snapshots experiment=tiger_train_flat data_dir=$D "semantic_id_path='$SID'" \
  num_hierarchies=4 pilot.run_name=clean pilot.snapshot_dir=outputs/rec_clean/snapshots
```

### Verified here (CPU, toy data; no real data, no GPU)
- `pytest tests/pilot`: 37 passed (torch 2.6.0, lightning 2.5.0, transformers 4.47.0,
  tensorflow 2.22, Python 3.13).
- The window inputs are tensor-identical to the repo's `collate_fn_train` output, including the
  trim. The scorer's per-level CE averaged over the batch and summed over levels equals
  `model_step`'s loss on a tiny TIGER.
- A real `src.train` run on toy TFRecords with both callbacks enabled wrote snapshots every 2
  steps, `run_meta.json` and `metrics.json`. Resuming from `last.ckpt` continued the
  counters. `score_snapshots` produced `loss_traj.npz` from those snapshots.
- On CPU this smoke run needed
  `data_loading.train_dataloader_config.dataloader.collate_fn.max_batch_size=16`, because the
  full model on 512 windows took over 10 GB of RAM. That override was for the CPU smoke test
  only, not for the real runs.
