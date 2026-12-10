# %% [markdown]
# # 01_train: TIGER training (smoke or full), evaluation, offline loss trajectories
#
# Set `RUN` and `MODE` in the first code cell.
#
# * `MODE = "smoke"`: ~300 optimizer steps with validation as configured, no snapshots.
#   Prints optimizer steps/sec, time per validation, peak GPU memory and projected wall-clock
#   for 5k / 10k / 20k optimizer steps; writes `smoke_report.json`. Then stops.
# * `MODE = "full"`: training with weights-only snapshots every `SNAPSHOT_EVERY_K` optimizer
#   steps, then (once training has finished) evaluation and the offline scorer.
#   Resumable across Kaggle sessions (see "How to resume" below).
#
# **Kaggle settings:** Accelerator = **GPU T4 x2** (one GPU is used), Internet = **on**.
# **Inputs:** the output of `00_prepare` (and, to resume, the previous output of this notebook).
# Run with **Save Version -> Save & Run All (Commit)** so `/kaggle/working/` is kept.

# %%
# ---- Run parameters (scripts/kaggle_job.py push --set KEY=VALUE rewrites these lines) --
RUN = "clean"            # "clean" or "poison_bandwagon_1pct"
MODE = "smoke"           # "smoke" or "full"
SNAPSHOT_EVERY_K = None  # optimizer steps between snapshots; fill in after the smoke run (target 20-40 snapshots)

# %%
# ---- Parameters -----------------------------------------------------------------------
REPO_URL = "https://github.com/soohanAbbasi/neighborhood-aware-unlearning.git"
BRANCH = "claude/trusting-johnson-pk088m"

SMOKE_MAX_STEPS = 300
SESSION_LIMIT_H = 9.0    # Kaggle session limit in hours: check the value shown in the Kaggle UI
SAFETY_MARGIN_H = 0.75   # stop this long before the limit (saving the output takes time)
MIN_STAGE_H = 1.0        # do not start an evaluation/scoring stage with less time left than this

REPO = "/tmp/nau"
WORKING = "/kaggle/working"

# %%
# ---- Environment check: fail early unless the GPU is a T4 with sm_75 kernels ----------
import json, os, platform, subprocess, sys, time

SESSION_T0 = time.time()
SESSION_KEY = time.strftime(f"01_train_{RUN}_{MODE}_%Y%m%dT%H%M%S")
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # single GPU, also on T4 x2 (trainer.devices=1)

assert RUN in ("clean", "poison_bandwagon_1pct"), RUN
assert MODE in ("smoke", "full"), MODE
if MODE == "full" and not (isinstance(SNAPSHOT_EVERY_K, int) and SNAPSHOT_EVERY_K > 0):
    raise ValueError("MODE='full' needs SNAPSHOT_EVERY_K (from smoke_report.json) as a positive int")

_probe = subprocess.run(
    [sys.executable, "-c",
     "import json, torch; ok = torch.cuda.is_available(); print(json.dumps({"
     "'torch': torch.__version__, 'cuda': torch.version.cuda, 'cuda_available': ok, "
     "'gpu': torch.cuda.get_device_name(0) if ok else None, "
     "'arch_list': torch.cuda.get_arch_list() if ok else []}))"],
    capture_output=True, text=True)
if _probe.returncode != 0:
    raise RuntimeError("Could not import torch:\n" + _probe.stderr)
ENV = json.loads(_probe.stdout.strip().splitlines()[-1])
print("python          :", platform.python_version())
print("torch           :", ENV["torch"], "| CUDA", ENV["cuda"])
print("GPU             :", ENV["gpu"])
print("torch arch list :", ENV["arch_list"])
if not ENV["gpu"]:
    raise RuntimeError("No CUDA GPU visible. Settings -> Accelerator -> 'GPU T4 x2', then restart.")
if "T4" not in ENV["gpu"]:
    raise RuntimeError(f"GPU is '{ENV['gpu']}', not a Tesla T4. This pilot targets T4 only "
                       "(do not use P100). Settings -> Accelerator -> 'GPU T4 x2'.")
if "sm_75" not in ENV["arch_list"]:
    raise RuntimeError(f"This torch build has no sm_75 kernels ({ENV['arch_list']}); it cannot run on a T4.")
print("OK: Tesla T4 with sm_75 kernels.")
print(f"SESSION_LIMIT_H = {SESSION_LIMIT_H} h, SAFETY_MARGIN_H = {SAFETY_MARGIN_H} h "
      f"-> work is planned to end {SESSION_LIMIT_H - SAFETY_MARGIN_H:.2f} h after the session start.")
print("REMINDER: check the session limit shown in the Kaggle UI (notebook editor, session/quota "
      "panel) and set SESSION_LIMIT_H in the parameters cell if it differs.")
if MODE == "full" and os.environ.get("KAGGLE_KERNEL_RUN_TYPE") == "Interactive":
    print("WARNING: interactive session. For MODE='full' use Save Version -> Save & Run All "
          "(Commit); an interactive session's /kaggle/working is lost when it ends.")

# %%
# ---- Clone the fork and install the pinned packages (same as 00_prepare) --------------
import glob, shutil

if os.path.isdir(REPO):
    shutil.rmtree(REPO)
subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, REPO_URL, REPO], check=True)
GIT_COMMIT = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True,
                            text=True, check=True).stdout.strip()
print("commit:", GIT_COMMIT)
os.chdir(REPO)
sys.path.insert(0, REPO)
from src.pilot import kaggle_utils as ku  # standard library only at import time

PINNED = ["lightning==2.5.0", "transformers==4.47.0", "torchmetrics==1.0.3",
          "hydra-core==1.3.2", "hydra-colorlog==1.2.0", "rootutils", "rich", "pytest"]
NEEDED_IMPORTS = {"tensorflow": "tensorflow-cpu==2.18.0", "google.cloud.bigquery": "google-cloud-bigquery",
                  "pyarrow": "pyarrow", "fsspec": "fsspec", "psutil": "psutil", "pandas": "pandas",
                  "sentencepiece": "sentencepiece"}
if not ku.torch_is_usable(ENV["torch"]) or not ENV["cuda_available"]:
    raise RuntimeError(f"Kaggle torch {ENV['torch']} is too old or has no CUDA; PLAN.md §g needs >= 2.4.")
os.makedirs("/tmp/pilot", exist_ok=True)
CONSTRAINTS = "/tmp/pilot/constraints.txt"
with open(CONSTRAINTS, "w") as f:
    f.write(f"torch=={ENV['torch']}\n")

def pip_install(packages):
    cmd = ku.pip_install_command(packages, CONSTRAINTS)
    print("$", " ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout[-3000:], r.stderr[-3000:])
    if r.returncode != 0:
        raise RuntimeError("pip install failed (see above)")

pip_install(PINNED)
missing = [p for m, p in NEEDED_IMPORTS.items()
           if subprocess.run([sys.executable, "-c", f"import {m}"], capture_output=True).returncode != 0]
print("missing imports -> installing:", missing or "none")
if missing:
    pip_install(missing)

PY = sys.executable
RUN_DIR = f"{WORKING}/run/{RUN}"                      # hydra.run.dir of the full run (fixed)
PILOT_OUT = f"{WORKING}/outputs/pilot/{RUN}"          # = outputs/pilot/<run_name>/
SMOKE_DIR = f"{WORKING}/smoke/{RUN}"
os.makedirs(PILOT_OUT, exist_ok=True)
# outputs/ of the clone points to /kaggle/working/outputs, so outputs/pilot/<RUN> is kept.
if not os.path.islink(os.path.join(REPO, "outputs")):
    shutil.rmtree(os.path.join(REPO, "outputs"), ignore_errors=True)
    os.symlink(f"{WORKING}/outputs", os.path.join(REPO, "outputs"))

CLOCK = ku.SessionClock(start=SESSION_T0)
GPU_LEDGER = os.path.join(SMOKE_DIR if MODE == "smoke" else PILOT_OUT, "gpu_time.json")

def gpu_time(label):
    CLOCK.report(label)
    total = ku.update_gpu_ledger(GPU_LEDGER, SESSION_KEY, label, CLOCK.elapsed_hours())
    print(f"[GPU time] total recorded for {RUN}/{MODE} (all sessions): {total:.2f} h")

def hours_left():
    return SESSION_LIMIT_H - SAFETY_MARGIN_H - CLOCK.elapsed_hours()

def run(cmd, log_path, budget_seconds=None):
    print("$", " ".join(cmd), flush=True)
    res = ku.run_with_budget(cmd, budget_seconds, log_path, cwd=REPO)
    print(f"[exit {res['returncode']}, {res['seconds'] / 60:.1f} min, budget hit: {res['budget_hit']}] log: {log_path}")
    return res

gpu_time("setup")

# %% [markdown]
# ## Attach `prepared/` and link it into the repo

# %%
markers = glob.glob("/kaggle/input/**/prepared/PREPARED_OK.json", recursive=True)
if not markers:
    raise FileNotFoundError("prepared/PREPARED_OK.json not found under /kaggle/input. "
                            "Add the output of 00_prepare as an input (Add Input -> Your Work).")
PREP = os.path.dirname(sorted(markers)[0])
PREP_INFO = ku.read_json(os.path.join(PREP, "PREPARED_OK.json"))
print("prepared:", PREP, "| created", PREP_INFO["created"], "| commit", PREP_INFO["git_commit"])
if PREP_INFO.get("count_warnings"):
    print("WARNING (from 00_prepare): dataset counts differ:", PREP_INFO["count_warnings"])

AMAZON = os.path.join(REPO, "src", "data", "amazon_data")
os.makedirs(AMAZON, exist_ok=True)
for name, rel in (("beauty", PREP_INFO["paths"]["clean_data"]),
                  ("beauty_spam_unpopular", PREP_INFO["paths"]["poisoned_data"]),
                  ("beauty_sid.pt", PREP_INFO["paths"]["semantic_ids"])):
    link = os.path.join(AMAZON, name)
    if os.path.lexists(link):
        os.remove(link)
    os.symlink(os.path.join(PREP, rel), link)
CLEAN_DATA = os.path.join(AMAZON, "beauty")
SID = os.path.join(AMAZON, "beauty_sid.pt")
DATA = CLEAN_DATA if RUN == "clean" else os.path.join(AMAZON, "beauty_spam_unpopular")
MANIFEST = os.path.join(DATA, "forget_manifest.json") if RUN != "clean" else None
print("training data:", DATA, "->", os.path.realpath(DATA))
if MANIFEST:
    print("poison manifest:", json.dumps(ku.manifest_summary(ku.read_json(MANIFEST)), indent=2))

# Overrides shared by every TIGER call (CLAUDE.md: seed 2, single GPU, no model changes).
TIGER_COMMON = ["experiment=tiger_train_flat", f"data_dir='{DATA}'", f"semantic_id_path='{SID}'",
                "num_hierarchies=4", "seed=2", "trainer.devices=1", "trainer.strategy=auto",
                "trainer.sync_batchnorm=false", "++should_skip_retry=True"]

# %% [markdown]
# ## MODE = "smoke": ~300 optimizer steps, timing report, projection

# %%
if MODE == "smoke":
    from omegaconf import OmegaConf
    import torch

    if os.path.isdir(SMOKE_DIR):
        shutil.rmtree(SMOKE_DIR)  # a fresh, unresumed measurement
    os.makedirs(SMOKE_DIR)
    timing_path = os.path.join(SMOKE_DIR, "timing.json")
    cmd = [PY, "-m", "src.train", *TIGER_COMMON, f"trainer.max_steps={SMOKE_MAX_STEPS}", "test=False",
           f"hydra.run.dir={SMOKE_DIR}",
           "+callbacks@callbacks.pilot_timing=pilot_timing", f"callbacks.pilot_timing.out_path={timing_path}",
           "+callbacks@callbacks.pilot_run_meta=pilot_run_meta", f"callbacks.pilot_run_meta.out_dir={SMOKE_DIR}/pilot"]
    res = run(cmd, os.path.join(SMOKE_DIR, "train.log"))
    if res["returncode"] != 0:
        raise RuntimeError("smoke training failed; see the log above")

    timing = ku.read_json(timing_path)
    exp_cfg = OmegaConf.load(os.path.join(REPO, "configs/experiment/tiger_train_flat.yaml"))
    tcfg = exp_cfg.trainer
    val_every_steps = int(tcfg.val_check_interval) // int(tcfg.accumulate_grad_batches)
    last = torch.load(os.path.join(SMOKE_DIR, "checkpoints", "last.ckpt"), map_location="cpu", weights_only=False)
    snapshot_bytes = sum(t.numel() * t.element_size() for t in last["state_dict"].values())
    n_params = sum(t.numel() for t in last["state_dict"].values())
    sps, val_s = timing["optimizer_steps_per_sec"], timing["mean_validation_seconds"]
    projection = ku.project_runtime(sps, val_s or 0.0, val_every_steps,
                                    session_hours=SESSION_LIMIT_H - SAFETY_MARGIN_H)
    report = {
        "run": RUN, "gpu": ENV["gpu"], "torch": ENV["torch"], "git_commit": GIT_COMMIT,
        "smoke_max_steps": SMOKE_MAX_STEPS, "timing": timing,
        "val_every_optimizer_steps": val_every_steps,
        "batch_size_per_device": OmegaConf.select(
            exp_cfg, "data_loading.train_dataloader_config.dataloader.batch_size_per_device"),
        "accumulate_grad_batches": int(tcfg.accumulate_grad_batches),
        "model_parameters_in_state_dict": int(n_params),
        "snapshot_size_bytes_estimate": int(snapshot_bytes),
        "last_ckpt_size_bytes": os.path.getsize(os.path.join(SMOKE_DIR, "checkpoints", "last.ckpt")),
        "projection": projection,
        "note": "Projection = train time at the measured rate + one validation every "
                f"{val_every_steps} optimizer steps. Early stopping (patience 10 validations) "
                "decides the real length, which is unknown until the full run.",
    }
    with open(os.path.join(PILOT_OUT, "smoke_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    shutil.copy2(os.path.join(PILOT_OUT, "smoke_report.json"), os.path.join(SMOKE_DIR, "smoke_report.json"))

    gb = 1024 ** 3
    print("\n" + "=" * 80 + "\nSMOKE REPORT")
    print(f"optimizer steps           : {timing['optimizer_steps']}")
    print(f"optimizer steps / sec     : {sps:.3f}  (training only, validation excluded)")
    print(f"validations               : {len(timing['validation_seconds'])} at steps {timing['validation_at_steps']}")
    val_txt = f"{val_s / 60:.1f} min (mean)" if val_s else "n/a (no validation ran)"
    print(f"time per validation       : {val_txt}; sanity check {timing['sanity_check_seconds']} s")
    print(f"peak GPU memory           : allocated {(timing['peak_gpu_memory_allocated_bytes'] or 0) / gb:.2f} GB, "
          f"reserved {(timing['peak_gpu_memory_reserved_bytes'] or 0) / gb:.2f} GB")
    print(f"snapshot size (weights)   : {snapshot_bytes / 1024 ** 2:.1f} MB; last.ckpt "
          f"{report['last_ckpt_size_bytes'] / 1024 ** 2:.1f} MB")
    print(f"validation every          : {val_every_steps} optimizer steps")
    print("\nprojected wall-clock (training + validation):")
    for r in projection:
        print(f"  {r['optimizer_steps']:>6} steps: {r['total_hours']:6.2f} h  (train {r['train_hours']:.2f} h + "
              f"{r['validations']} validations {r['validation_hours']:.2f} h) -> {r['kaggle_sessions']} session(s) of {r['session_hours']:.2f} h; "
              f"K for 20/30/40 snapshots: {r['K_for_snapshots']}")
    print("=" * 80)
    print("Send smoke_report.json back; SNAPSHOT_EVERY_K is chosen from it.")
    gpu_time("smoke run")

# %% [markdown]
# ## MODE = "full": training with snapshots (resumable)
#
# ### How to resume after a Kaggle session ends
# 1. Let the committed version finish. Training stops itself
#    `SAFETY_MARGIN_H` before the session limit; the latest `last.ckpt` (written at every
#    validation, i.e. every 100 optimizer steps) is in this version's output.
# 2. Open this notebook -> **Edit**. **Add Input -> Your Work -> Notebooks -> 01_train**
#    (the version that just ran; remove an older 01_train input of the same RUN).
#    Keep the `00_prepare` input. Do not change `RUN`, `MODE` or `SNAPSHOT_EVERY_K`.
# 3. **Save Version -> Save & Run All (Commit)**. The next cell copies
#    `run/<RUN>/` and `outputs/pilot/<RUN>/` back into `/kaggle/working/`, and training
#    continues with `ckpt_path=/kaggle/working/run/<RUN>/checkpoints/last.ckpt` and the same
#    `hydra.run.dir`. When training is finished (`TRAINING_DONE.json`), later versions skip
#    training and run only the missing evaluation/scoring stages.

# %%
TRAIN_DONE = False
if MODE == "full":
    prev = ku.find_resume_run_dir("/kaggle/input", RUN)
    if prev and not os.path.isdir(RUN_DIR):
        print("restoring previous run from", prev)
        shutil.copytree(prev, RUN_DIR, symlinks=True)
        prev_pilot = os.path.join(os.path.dirname(os.path.dirname(prev)), "outputs", "pilot", RUN)
        if os.path.isdir(prev_pilot):
            shutil.copytree(prev_pilot, PILOT_OUT, symlinks=True, dirs_exist_ok=True)
    else:
        print("no previous run attached" if not prev else f"{RUN_DIR} already exists; not restoring")
    os.makedirs(RUN_DIR, exist_ok=True)
    LAST = os.path.join(RUN_DIR, "checkpoints", "last.ckpt")
    DONE_MARKER = os.path.join(RUN_DIR, "TRAINING_DONE.json")
    TRAIN_DONE = os.path.isfile(DONE_MARKER)
    if TRAIN_DONE:
        print("training already finished:", ku.read_json(DONE_MARKER))
    else:
        cmd = [PY, "-m", "src.train", *TIGER_COMMON, "test=False", f"hydra.run.dir={RUN_DIR}",
               "+callbacks@callbacks.pilot_snapshot=pilot_snapshot",
               f"callbacks.pilot_snapshot.every_n_train_steps={SNAPSHOT_EVERY_K}",
               "+callbacks@callbacks.pilot_run_meta=pilot_run_meta",
               f"callbacks.pilot_run_meta.out_dir={PILOT_OUT}"]
        if os.path.isfile(LAST):
            print(f"resuming from {LAST} (global_step {ku.read_global_step(LAST)})")
            cmd.append(f"ckpt_path='{LAST}'")
        budget = hours_left() * 3600
        print(f"training budget for this session: {budget / 3600:.2f} h")
        res = run(cmd, os.path.join(RUN_DIR, "train.log"), budget_seconds=budget)
        if res["budget_hit"]:
            step = ku.read_global_step(LAST) if os.path.isfile(LAST) else None
            print("\n" + "#" * 80 + f"\nSession budget reached at last.ckpt global_step={step}. "
                  "Training is NOT finished.\nResume: attach this version's output as an input and "
                  "Save & Run All again (see 'How to resume').\n" + "#" * 80)
        elif res["returncode"] != 0:
            raise RuntimeError(f"training failed (exit {res['returncode']}); see {RUN_DIR}/train.log")
        else:
            TRAIN_DONE = True
            done = {"finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "last_global_step": ku.read_global_step(LAST) if os.path.isfile(LAST) else None,
                    "snapshots": len(glob.glob(os.path.join(RUN_DIR, "snapshots", "*.ckpt")))}
            with open(DONE_MARKER, "w") as f:
                json.dump(done, f, indent=2)
            print("TRAINING FINISHED:", done)
    gpu_time("training")

# %% [markdown]
# ## Evaluation of the best checkpoint
# Primary: repo default decoding (beam 10, unconstrained) -> `metrics.json`.
# Secondary: beam 20 + constrained decoding -> `metrics_beam20_constrained.json`.
# Both on the clean test split (full catalog). The poisoned run also gets SH/ASI from its manifest.

# %%
def evaluate(best_ckpt, out_name, metrics_filename, extra):
    cmd = [PY, "-m", "scripts.eval_ckpt_on_test", "experiment=tiger_train_flat",
           f"data_dir='{CLEAN_DATA}'", f"semantic_id_path='{SID}'", f"ckpt_path='{best_ckpt}'",
           "num_hierarchies=4", "seed=2", "train=False", "test=True",
           "trainer.devices=1", "trainer.strategy=auto", "trainer.sync_batchnorm=false",
           "trainer.num_nodes=1", "trainer.deterministic=true",
           "callbacks.model_checkpoint=null", "callbacks.early_stopping=null", "++should_skip_retry=True",
           "+callbacks@callbacks.pilot_run_meta=pilot_run_meta", f"callbacks.pilot_run_meta.out_dir='{PILOT_OUT}'",
           f"callbacks.pilot_run_meta.metrics_filename={metrics_filename}",
           "callbacks.pilot_run_meta.compute_dataset_counts=false",
           f"hydra.run.dir={RUN_DIR}/{out_name}", *extra]
    if MANIFEST:
        cmd.append(f"spam_forget_manifest='{MANIFEST}'")
    res = run(cmd, os.path.join(RUN_DIR, out_name + ".log"))
    if res["returncode"] != 0:
        raise RuntimeError(f"evaluation {out_name} failed; see {RUN_DIR}/{out_name}.log")
    return ku.read_json(os.path.join(PILOT_OUT, metrics_filename))

def show_metrics(payload, title):
    m = payload["metrics"]
    print(f"\n{title}  (beam width {payload['decoding']['beam_width']}, "
          f"constrained {payload['decoding']['constrained_decoding']})")
    for k in sorted(m):
        print(f"  {k:<22} {m[k]:.5f}")
    if MANIFEST:
        print("  spam exposure (target items from the manifest):", ku.spam_metrics(m) or "none logged")

if MODE == "full" and TRAIN_DONE:
    run_meta_path = os.path.join(PILOT_OUT, "run_meta.json")
    BEST = ku.best_checkpoint(RUN_DIR, ku.read_json(run_meta_path) if os.path.isfile(run_meta_path) else None)
    print("best checkpoint:", BEST)
    primary_path = os.path.join(PILOT_OUT, "metrics.json")
    if os.path.isfile(primary_path):
        primary = ku.read_json(primary_path)
    elif hours_left() >= MIN_STAGE_H:
        primary = evaluate(BEST, "eval_default", "metrics.json", [])
    else:
        primary = None
        print(f"only {hours_left():.2f} h left: primary evaluation skipped; re-run to continue.")
    if primary:
        show_metrics(primary, "PRIMARY (repo default decoding)")
        if RUN == "clean":
            ok, gate = ku.gate_check(primary["metrics"])
            print("\n" + ku.big_text("PASS" if ok else "FAIL"))
            print(f"\nREPRODUCTION GATE: {'PASS' if ok else 'FAIL'}  "
                  f"Recall@10 = {gate['recall@10']:.4f} (>= {gate['recall_min']}),  "
                  f"NDCG@10 = {gate['ndcg@10']:.4f} (>= {gate['ndcg_min']})")
            with open(os.path.join(PILOT_OUT, "gate.json"), "w") as f:
                json.dump(gate, f, indent=2)
            if not ok:
                print("Gate FAILED: stop here and report (CLAUDE.md). Do not run the poisoned analysis.")
    gpu_time("primary evaluation")

# %%
if MODE == "full" and TRAIN_DONE:
    secondary_path = os.path.join(PILOT_OUT, "metrics_beam20_constrained.json")
    if os.path.isfile(secondary_path):
        secondary = ku.read_json(secondary_path)
    elif hours_left() >= MIN_STAGE_H:
        secondary = evaluate(BEST, "eval_beam20_constrained", "metrics_beam20_constrained.json",
                             ["+model.top_k_for_generation=20", "+model.should_check_prefix=true"])
    else:
        secondary = None
        print(f"only {hours_left():.2f} h left: secondary evaluation skipped; re-run to continue.")
    if secondary:
        show_metrics(secondary, "SECONDARY (beam 20, constrained) - reported separately")
    gpu_time("secondary evaluation")

# %% [markdown]
# ## Offline scorer over all snapshots -> `loss_traj.npz` (+ `labels.csv` for the poisoned run)

# %%
if MODE == "full" and TRAIN_DONE:
    traj_path = os.path.join(PILOT_OUT, "loss_traj.npz")
    if os.path.isfile(traj_path):
        print("loss_traj.npz already exists")
    elif hours_left() >= MIN_STAGE_H:
        cmd = [PY, "-m", "src.pilot.score_snapshots", "experiment=tiger_train_flat",
               f"data_dir='{DATA}'", f"semantic_id_path='{SID}'", "num_hierarchies=4",
               f"pilot.run_name={RUN}", f"pilot.out_dir='{PILOT_OUT}'",
               f"pilot.snapshot_dir='{RUN_DIR}/snapshots'"]
        if RUN != "clean":
            cmd.append("pilot.write_labels=true")
        res = run(cmd, os.path.join(RUN_DIR, "score_snapshots.log"))
        if res["returncode"] != 0:
            raise RuntimeError(f"scorer failed; see {RUN_DIR}/score_snapshots.log")
    else:
        print(f"only {hours_left():.2f} h left: scoring skipped; re-run to continue.")
    if os.path.isfile(traj_path):
        import numpy as np
        z = np.load(traj_path)
        print("loss_traj:", z["loss_traj"].shape, z["loss_traj"].dtype, "| snapshots at steps",
              z["checkpoint_steps"].tolist())
        print("score_meta:", json.dumps(ku.read_json(os.path.join(PILOT_OUT, "score_meta.json")), indent=1)[:2000])
        if RUN != "clean":
            import csv
            with open(os.path.join(PILOT_OUT, "labels.csv")) as f:
                rows = list(csv.DictReader(f))
            print(f"labels.csv: {len(rows)} users, {sum(r['is_fake'] == '1' for r in rows)} fake")
    gpu_time("offline scoring")

# %% [markdown]
# ## Zip `outputs/pilot/<RUN>/` for download

# %%
if MODE == "full":
    zip_base = f"{WORKING}/pilot_{RUN}"
    shutil.make_archive(zip_base, "zip", root_dir=os.path.dirname(PILOT_OUT), base_dir=RUN)
    print("download:", zip_base + ".zip", f"({os.path.getsize(zip_base + '.zip') / 1024 ** 2:.1f} MB)")
    print("contents of", PILOT_OUT, ":", sorted(os.listdir(PILOT_OUT)))
elif MODE == "smoke":
    print("download:", os.path.join(PILOT_OUT, "smoke_report.json"))
subprocess.run(["du", "-sh", WORKING])
gpu_time("end of notebook")
