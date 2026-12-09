# Project: Code-level poisoning detection for semantic-ID generative recommenders (PILOT)

## Goal of the pilot
Answer one question cheaply: when fake users are injected into training data, does the
per-code-level training loss trajectory of TIGER separate fake users from real users?
Go/no-go: AUROC >= 0.80 -> go; 0.60-0.80 -> weak signal; ~0.50 -> rethink.

## Fixed setup
- Base code: fork of https://github.com/pierre-lubitzsch/neighborhood-aware-unlearning
  (NAU; itself a fork of Snap's GRID; Hydra + PyTorch Lightning). License: non-commercial
  research only. Keep the original LICENSE and attribution.
- Dataset: Amazon-2014 Beauty, P5 5-core release as used by the repo
  (expected ~22,363 users, ~12,101 items, ~198,502 interactions). Verify and print actual counts.
- Victim: TIGER as configured in the repo, semantic IDs = RQ-KMeans 3 levels x 256 codes
  (+ collision code if the repo uses one). Do not change model hyperparameters.
- Poison: the repo's own poison.sh / bandwagon attack at 1% fake users (~224-226 users).
  Fake users go into TRAINING data only. Save ground-truth labels (user_id -> is_fake).
- Poison target strategy: unpopular (poison.sh default).
- Seeds: 2 for data, poisoning and TIGER training. The RQ-KMeans semantic-ID step keeps the
  repo default seed 42.
- Precision: TIGER as configured (32-true). The RQ-KMeans train and inference steps run with
  trainer.precision=32 (the repo default bf16-mixed is not usable on the target GPU).
- Single GPU: always pass trainer.devices=1 (also on Kaggle T4 x2). Runs will execute on Kaggle
  T4 (~9-12 h session limit; do not rely on P100), so training MUST support checkpoint + resume.
- Data: downloaded on Kaggle via gdown (internet on); flan-t5-xl from Hugging Face on Kaggle.
- New pilot code lives in src/pilot/ and tests/pilot/. Do not edit .gitignore.

## Loss trajectories (decided)
- Offline scoring only (option A). An extra ModelCheckpoint (Hydra flag, off by default) saves
  weights-only snapshots every K optimizer steps (save_top_k=-1). K is set after the smoke run
  (target 20-40 snapshots).
- Scorer src/pilot/score_snapshots.py: per snapshot, model.eval() + no_grad over ALL training
  users, deterministic windows = all n-1 "full prefix -> next item" windows per user, with the
  same 120-token left trim as training. Per-level CE (reduction='none') averaged over each
  user's windows. model_step and training are not touched.

## Reproduction gate (clean run)
- Recall@10 >= 0.045 and NDCG@10 >= 0.024 on Beauty test (full catalog).
- Gate and validation use the repo default decoding: beam width 10, unconstrained
  (should_check_prefix=false), because the reference numbers come from that setting.
- Secondary result: evaluate the final checkpoint also with +model.top_k_for_generation=20
  +model.should_check_prefix=true and report it separately.
- Always record beam width and the constraint flag in run_meta.json / metrics.
- References: GRID TIGER RQ-KMeans 0.0639 / 0.0347; NAU retrained NDCG@10 = 0.03766
  (NAU tables print NDCG x100).
- If the gate fails, stop and report; do not continue to the poisoned analysis.

## Coding rules
- Code comments and docstrings in English.
- Read the actual source before editing; never assume file or function names.
- Instrumentation must NOT change training: the optimized loss stays exactly the same
  (mean reduction); per-token losses are computed with reduction='none' only for logging,
  under torch.no_grad() / detach().
- Everything configurable through Hydra flags; default = off, so the original pipeline is untouched.
- Write small unit tests (pytest) on toy tensors for every new function; run them after each change.
- Commit to git after each completed step with a clear message.
- Never invent or estimate results. If something cannot be run here, say so and give the exact
  command for me to run on Kaggle.
- Ask me before any design change that is not described in the prompt.

## Outputs (all under outputs/pilot/<run_name>/)
- run_meta.json: GPU name, torch/CUDA versions, wall-clock time, peak GPU memory, steps, epochs,
  dataset counts, beam width, seed, git commit hash.
- loss_traj.npz: per-user loss trajectories, shape [num_train_users, num_checkpoints, num_levels],
  float16, plus user_ids, checkpoint_steps, history_length per user.
- labels.csv: user_id, is_fake (poisoned run only).
- metrics.json: test Recall/NDCG@{5,10} (repo-default decoding), plus the secondary
  beam-20 constrained result in a separate file; each records beam width and constraint flag.
