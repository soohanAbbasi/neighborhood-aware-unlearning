# 01_train: TIGER training (clean or poisoned Beauty) and test evaluation on one Kaggle T4.
# Percent-format script; notebooks/01_train.ipynb is generated from it with
#   python -m src.pilot.notebook notebooks/01_train.py notebooks/01_train.ipynb

# %% [markdown]
# # 01_train: TIGER training and evaluation
#
# Kaggle settings: **Accelerator: GPU T4 x2** (only one GPU is used), **Internet: on**.
# Inputs (Add Input -> Your Work):
# - the 00_prepare output (required; found automatically under `/kaggle/input`; the `.tar`
#   copies are used if its folders are missing);
# - `MODE = "full"` only: the previous version of this notebook, to resume a stopped run.
#
# - `MODE = "smoke"`: `SMOKE_STEPS` optimizer steps with validation as configured, then
#   `smoke_report.json` (steps/s, seconds per validation, peak GPU memory, projected wall
#   clock for 5k/10k/20k optimizer steps). Nothing is evaluated.
# - `MODE = "profile"`: speed audit (SPEED_AUDIT.md), measurement only. Short throwaway runs
#   of `PROFILE_STEPS` optimizer steps without validation: fp32 with 0/1/2 dataloader workers,
#   fp16 AMP, and (on T4 x2) DDP on 2 GPUs with accumulation 8, all at 512 users per optimizer
#   step. Host (data) vs device (GPU) time per micro-batch, peak memory, a worst-case
#   micro-batch (512 windows) -> `profile_report.json`. Nothing is trained for real.
# - `MODE = "full"`: training (repo config, one device) with checkpoints in
#   `/kaggle/working/run/`. Training stops cleanly at a validation before the session limit
#   and prints `RESUME NEEDED`; then attach this notebook's output and run it again. After
#   training: test evaluation of the best checkpoint with the repo default decoding (beam 10,
#   unconstrained) -> `metrics.json` and the reproduction gate; then beam 20 + constrained
#   decoding -> `metrics_beam20_constrained.json`.
#
# `run.tar` and `logs.tar` are single-file copies of `run/` and `logs/`, refreshed after
# every stage. The last cell prints a SUMMARY block.

# %%
# Parameters
REPO_URL = "https://github.com/soohanAbbasi/neighborhood-aware-unlearning"
BRANCH = "fresh-start"
RUN = "clean"             # "clean" (Beauty) or "poison" (beauty_spam_unpopular)
MODE = "smoke"            # "smoke", "full" or "profile"
SESSION_LIMIT_H = 9.0
SMOKE_STEPS = 300         # optimizer steps in smoke mode
PROFILE_STEPS = 8         # profile mode: optimizer steps per variant (the first 2 are warm-up)
SMOKE_VAL_S = 164.0       # profile mode: seconds per validation measured by the T4 smoke run
EVAL_RESERVE_H = 1.5      # full mode: training stops this long before SESSION_LIMIT_H
MIN_EVAL_H = 0.5          # an evaluation starts only if at least this much time is left

SEED = 2
WORK = "/tmp/sidsec"      # repo clone and extracted data (not saved as notebook output)
OUT = "/kaggle/working"
INPUT_ROOT = "/kaggle/input"
TRAIN_EXTRA = []          # extra Hydra overrides for training; empty = repo config
# Only if the T4 smoke run hits CUDA OOM (pre-registered rule, CLAUDE.md), use exactly:
# TRAIN_EXTRA = ["data_loading.train_dataloader_config.dataloader.batch_size_per_device=16",
#                "data_loading.train_dataloader_config.dataloader.collate_fn.max_batch_size=256",
#                "trainer.accumulate_grad_batches=32", "trainer.val_check_interval=3200"]
EVAL_EXTRA = []           # extra Hydra overrides for evaluation; empty = repo config

# %%
# Environment check: fail early unless the GPU is a Tesla T4.
import os, platform, subprocess, sys, time

START = time.time()
if RUN not in ("clean", "poison"):
    raise ValueError(f"RUN must be 'clean' or 'poison', got {RUN!r}")
if MODE not in ("smoke", "full", "profile"):
    raise ValueError(f"MODE must be 'smoke', 'full' or 'profile', got {MODE!r}")
import torch

name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
cap = torch.cuda.get_device_capability(0) if name else None
arch = torch.cuda.get_arch_list() if torch.cuda.is_available() else []
print("Python      ", platform.python_version())
print("torch       ", torch.__version__, "| CUDA", torch.version.cuda)
print("GPUs        ", torch.cuda.device_count(), "| GPU 0:", name, "| capability", cap)
print("arch list   ", arch)
print("RUN", RUN, "| MODE", MODE, "| SESSION_LIMIT_H", SESSION_LIMIT_H)
TORCH_VERSION = torch.__version__
problems = []
if not name:
    problems.append("no CUDA GPU visible: set Accelerator to 'GPU T4 x2' in the notebook settings")
else:
    if "T4" not in name:
        problems.append(f"GPU is {name!r}, expected a Tesla T4: set Accelerator to 'GPU T4 x2'")
    if cap != (7, 5):
        problems.append(f"compute capability {cap}, expected (7, 5) for a T4")
    if "sm_75" not in arch:
        problems.append(f"this torch build has no sm_75 (T4) kernels: {arch}")
if problems:
    raise RuntimeError("STOP: " + "; ".join(problems))
print("GPU check: PASS")

# %%
# Clone the repo (branch fresh-start). /kaggle/working must not hold an earlier run.
import shutil

REPO = os.path.join(WORK, "repo")
RUN_DIR = os.path.join(OUT, "run")
LOGS = os.path.join(OUT, "logs")
if os.path.exists(RUN_DIR):
    raise RuntimeError(f"STOP: {RUN_DIR} already exists; start from a fresh session "
                       "(a previous run is resumed from the attached input)")
shutil.rmtree(WORK, ignore_errors=True)
os.makedirs(WORK)
os.makedirs(LOGS, exist_ok=True)
subprocess.run(["git", "clone", "--branch", BRANCH, "--depth", "1", REPO_URL, REPO], check=True)
os.chdir(REPO)
sys.path.insert(0, REPO)
GIT_COMMIT = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                            check=True).stdout.strip()
print("commit", GIT_COMMIT)

# %%
# Minimal pinned install (same as 00_prepare). Kaggle's torch is kept.
PINS = ["hydra-core==1.3.2", "hydra-colorlog==1.2.0", "omegaconf==2.3.0", "rootutils==1.0.7",
        "lightning==2.5.0", "torchmetrics==1.0.3", "transformers==4.47.0", "tokenizers==0.21.0",
        "python-dotenv==1.0.1"]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PINS], check=True)
NEEDED = {"google.cloud.bigquery": "google-cloud-bigquery==3.29.0",  # src/utils/inference_utils.py
          "psutil": "psutil==6.1.1", "pyarrow": "pyarrow==20.0.0", "pandas": "pandas==2.3.0",
          "scipy": "scipy==1.15.3", "fsspec": "fsspec==2024.9.0", "rich": "rich==13.7.1",
          "tensorflow": "tensorflow-cpu==2.18.0", "yaml": "pyyaml==6.0.2", "pytest": "pytest==8.3.2"}
missing = [spec for mod, spec in NEEDED.items()
           if subprocess.run([sys.executable, "-c", f"import {mod}"], capture_output=True).returncode]
if missing:
    print("installing missing:", missing)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
after = subprocess.run([sys.executable, "-c", "import torch; print(torch.__version__)"],
                       capture_output=True, text=True, check=True).stdout.strip()
if after != TORCH_VERSION:
    raise RuntimeError(f"STOP: pip changed torch from {TORCH_VERSION} to {after}")
subprocess.run([sys.executable, "-c", "import hydra, lightning, transformers, tensorflow, rootutils, "
                "psutil, pyarrow, google.cloud.bigquery; "
                "print('imports OK: lightning', lightning.__version__, '| transformers', "
                "transformers.__version__, '| tensorflow', tensorflow.__version__)"], check=True)

# %%
# Pilot unit tests: stop if any fails.
import json

from src.pilot import beauty_data as BD
from src.pilot import prepare as P
from src.pilot import train_run as T


def snapshot():
    """Single-file .tar copies of run/ and logs/ (kept even if a later stage fails)."""
    for d in (RUN_DIR, LOGS):
        if os.path.isdir(d) and os.listdir(d):
            P.tar_dir(d, d + ".tar")


def hours_left():
    return SESSION_LIMIT_H - (time.time() - START) / 3600


res = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/pilot"],
                     capture_output=True, text=True)
print(res.stdout[-3000:], res.stderr[-2000:])
with open(os.path.join(LOGS, "pytest.log"), "w") as f:
    f.write(res.stdout + res.stderr)
TESTS = res.stdout.strip().splitlines()[-1] if res.stdout.strip() else "no output"
if res.returncode != 0:
    raise RuntimeError(f"STOP: pilot unit tests failed: {TESTS}")
print("unit tests: PASS |", TESTS)

# %%
# Input: the 00_prepare output. Verify the SID table (sha256 and statistics) and the data
# (clean split digests against beauty_report.json; poisoned data: labels cross-check).
PREPARED = T.find_prepared(INPUT_ROOT)
print("00_prepare output:", PREPARED)
SID = os.path.join(PREPARED, "beauty_sid.pt")
SID_SHA256 = P.sha256_file(SID)
SID_REPORT = P.sid_table_report(SID, T.VERIFIED_SID["shape"][1])
print("SID table", SID_REPORT, "| sha256", SID_SHA256)
errors = SID_REPORT["errors"] + P.sid_expectation_errors(SID_REPORT, T.VERIFIED_SID)
if not SID_SHA256.startswith(T.SID_SHA256_PREFIX):
    errors.append(f"SID sha256 {SID_SHA256[:12]}..., expected {T.SID_SHA256_PREFIX}...")
if errors:
    raise RuntimeError("STOP: SID table: " + "; ".join(errors))

CLEAN, CLEAN_SRC = T.resolve_data_dir(PREPARED, T.RUNS["clean"], os.path.join(WORK, "data"))
REPORT = json.load(open(os.path.join(PREPARED, "beauty_report.json")))
CLEAN_DIGESTS = {s: BD.content_digest(os.path.join(CLEAN, s)) for s in T.SPLITS}
bad = [s for s in T.SPLITS if REPORT.get("content_sha256", {}).get(s) != CLEAN_DIGESTS[s]]
print(f"clean data: {CLEAN} (from {CLEAN_SRC}) | digests match beauty_report.json:", not bad)
if bad:
    raise RuntimeError(f"STOP: clean data differs from beauty_report.json in {bad}")
if RUN == "clean":
    DATA, DATA_DIGESTS = CLEAN, CLEAN_DIGESTS
else:
    DATA, src = T.resolve_data_dir(PREPARED, T.RUNS["poison"], os.path.join(WORK, "data"),
                                   need_manifest=True)
    MANIFEST = json.load(open(os.path.join(DATA, "forget_manifest.json")))
    LABELS, LABEL_ERRORS = P.labels_and_checks(CLEAN, DATA, MANIFEST)
    print(f"poisoned data: {DATA} (from {src}) | {sum(f for _, f in LABELS)} fake users")
    if LABEL_ERRORS:
        raise RuntimeError("STOP: poisoned data cross-check: " + "; ".join(LABEL_ERRORS))
    DATA_DIGESTS = {s: BD.content_digest(os.path.join(DATA, s)) for s in T.SPLITS}
INFO = {"run": RUN, "seed": SEED, "sid_sha256": SID_SHA256, "data": T.RUNS[RUN],
        "data_digest": DATA_DIGESTS, "prepared_input": PREPARED}
print("data check: PASS")

# %%
# Full mode: resume a previous run of this notebook if its output is attached.
STATE_PATH = os.path.join(OUT, "pilot_state.json")
PREV = T.find_previous_run(INPUT_ROOT, RUN) if MODE == "full" else None
if PREV:
    print("previous 01_train output:", PREV)
    print("restored:", T.restore_previous(PREV, OUT))
    prev_info = json.load(open(os.path.join(OUT, "run_info.json")))
    errors = T.run_info_errors(prev_info, INFO)
    if errors:
        raise RuntimeError("STOP: the attached run does not match this input: " + "; ".join(errors))
    INFO = {**prev_info, "prepared_input": PREPARED}
else:
    print("previous 01_train output: none" + (f" ({MODE} mode ignores it)" if MODE != "full" else ""))
STATE = T.load_state(STATE_PATH)
STATE.setdefault("sessions", []).append({"start_unix": START, "git_commit": GIT_COMMIT, "mode": MODE})
SESSION = len(STATE["sessions"])
if MODE == "full":
    json.dump(INFO, open(os.path.join(OUT, "run_info.json"), "w"), indent=1)
    T.save_state(STATE_PATH, STATE)
print(f"session {SESSION} | stages done:",
      [s for s in STATE.get("stages", {}) if T.stage_done(STATE, s)] or "none")
RESUME_NEEDED = None      # set to the stage that must continue in the next session

# %%
# MODE = "smoke": SMOKE_STEPS optimizer steps with validation as configured, timing report.
SMOKE = None
if MODE == "smoke":
    smoke_dir = os.path.join(WORK, "smoke_run")
    status_path = os.path.join(LOGS, "smoke_timer.json")
    P.run(T.train_command(DATA, SID, smoke_dir, SEED, max_steps=SMOKE_STEPS,
                          extra=T.timer_overrides(status_path, print_every_s=60) + TRAIN_EXTRA),
          os.path.join(LOGS, "smoke_train.log"),
          timeout_s=START + SESSION_LIMIT_H * 3600 - 600 - time.time())
    SMOKE = T.smoke_report(json.load(open(status_path)))
    SMOKE.update({"run": RUN, "smoke_steps": SMOKE_STEPS, "git_commit": GIT_COMMIT, "gpu": name,
                  "train_extra": TRAIN_EXTRA})
    json.dump(SMOKE, open(os.path.join(OUT, "smoke_report.json"), "w"), indent=1)
    m = SMOKE["measured"]
    print(f"optimizer steps: {m['global_step']} | {T.fmt(SMOKE['opt_steps_per_s_used'])} steps/s "
          f"(validation excluded; {SMOKE['rate_source']})")
    print(f"validations: {m['val_count']} | seconds each: {m['val_seconds']}")
    print(f"peak GPU memory: allocated {m['peak_gpu_mem_allocated_gb']} GB, "
          f"reserved {m['peak_gpu_mem_reserved_gb']} GB")
    for p in SMOKE["projections"]:
        print(f"projected {p['opt_steps']:>6d} optimizer steps: {p['total_h']:.2f} h "
              f"(train {p['train_h']:.2f} h + {p['validations']} validations {p['validation_h']:.2f} h)")
    snapshot()

# %%
# MODE = "profile": speed audit, measurement only (throwaway runs; nothing is kept but reports).
PROFILE = None
if MODE == "profile":
    from src.pilot import profiling as PR

    n_gpus = torch.cuda.device_count()
    reports = {}
    for vname, vflags in PR.profile_variants(n_gpus).items():
        out_json = os.path.join(LOGS, f"profile_{vname}.json")
        cmd = PR.merge_overrides(
            T.train_command(DATA, SID, os.path.join(WORK, "profile", vname), SEED,
                            max_steps=PROFILE_STEPS),
            PR.NO_VALIDATION + PR.profiler_overrides(out_json) + vflags + TRAIN_EXTRA)
        print(f"--- {vname}: {vflags or 'repo config'}", flush=True)
        clash = PR.conflicting_keys(TRAIN_EXTRA, vflags)
        if clash:  # e.g. the OOM rule's accumulation would replace DDP's
            reports[vname] = {"error": f"skipped: TRAIN_EXTRA also sets {clash}"}
            print(f"{vname} SKIPPED: {reports[vname]['error']}", flush=True)
            continue
        try:
            P.run(cmd, os.path.join(LOGS, f"profile_{vname}.log"),
                  timeout_s=min(1800, START + SESSION_LIMIT_H * 3600 - 600 - time.time()))
            reports[vname] = json.load(open(out_json))
        except Exception as e:  # one failed variant (e.g. OOM) must not hide the others
            reports[vname] = {"error": f"{type(e).__name__}: {e}"[:500]}
            print(f"{vname} FAILED: {reports[vname]['error']}", flush=True)
    PROFILE = {"variants": {k: {kk: vv for kk, vv in r.items() if kk != "rows"}
                            for k, r in reports.items()},
               "summary": PR.profile_summary(reports, SMOKE_VAL_S),
               "profile_steps": PROFILE_STEPS, "smoke_val_s": SMOKE_VAL_S, "gpus": n_gpus,
               "cpu_count": os.cpu_count(), "git_commit": GIT_COMMIT, "gpu": name}
    json.dump(PROFILE, open(os.path.join(OUT, "profile_report.json"), "w"), indent=1)
    print(f"{'variant':22s} {'s/step':>7s} {'speedup':>7s} {'host s/mb':>9s} {'dev s/mb':>8s} "
          f"{'host %':>6s} {'peak GB':>7s} {'worst GB':>8s} {'5k h':>6s} {'10k h':>6s}")
    for vname, r in PROFILE["summary"].items():
        wc = r["worst_case"] or {}
        print(f"{vname:22s} {T.fmt(r['s_per_opt_step'], '7.2f'):>7s} "
              f"{T.fmt(r['speedup_vs_baseline'], '7.2f'):>7s} "
              f"{T.fmt(r['host_s_per_micro_batch'], '9.3f'):>9s} "
              f"{T.fmt(r['device_s_per_micro_batch'], '8.3f'):>8s} "
              f"{T.fmt(None if r['host_share'] is None else 100 * r['host_share'], '6.1f'):>6s} "
              f"{T.fmt(r['peak_gpu_mem_allocated_gb'], '7.2f'):>7s} "
              f"{T.fmt(wc.get('peak_gpu_mem_allocated_gb'), '8.2f'):>8s} "
              f"{T.fmt(r['hours'].get(5000), '6.1f'):>6s} {T.fmt(r['hours'].get(10000), '6.1f'):>6s}")
    snapshot()

# %%
# MODE = "full": training, resumed from run/checkpoints/last.ckpt if present. Stops at a
# validation before SESSION_LIMIT_H - EVAL_RESERVE_H (TrainTimer callback).
if MODE == "full" and not T.stage_done(STATE, "train"):
    last = os.path.join(RUN_DIR, "checkpoints", "last.ckpt")
    ckpt = last if os.path.isfile(last) else None
    deadline = START + (SESSION_LIMIT_H - EVAL_RESERVE_H) * 3600
    status_path = os.path.join(LOGS, f"train_timer_session{SESSION}.json")
    print("training", "resumes from " + ckpt if ckpt else "starts from scratch",
          f"| deadline in {(deadline - time.time()) / 3600:.2f} h")
    if time.time() >= deadline:
        RESUME_NEEDED = "train"
    else:
        try:
            P.run(T.train_command(DATA, SID, RUN_DIR, SEED, ckpt_path=ckpt,
                                  extra=T.timer_overrides(status_path, deadline) + TRAIN_EXTRA),
                  os.path.join(LOGS, "train.log"),
                  timeout_s=START + SESSION_LIMIT_H * 3600 - 600 - time.time())
            STATUS = json.load(open(status_path))
        except P.CommandTimeout as e:
            print(e)
            STATUS = {"stop_reason": "killed_at_session_limit"}
        print("training status:", {k: STATUS.get(k) for k in ("stop_reason", "global_step",
                                                                "opt_steps_per_s", "early_stopping")})
        if STATUS["stop_reason"] in ("time_limit", "killed_at_session_limit"):
            RESUME_NEEDED = "train"
        else:
            T.mark_stage(STATE, "train", done=True, stop_reason=STATUS["stop_reason"],
                         global_step=STATUS["global_step"], session=SESSION)
        T.mark_stage(STATE, "train", sessions=STATE["stages"].get("train", {}).get("sessions", []) + [
            {"session": SESSION, "status": STATUS}])
        T.save_state(STATE_PATH, STATE)
    snapshot()

# %%
# Evaluation helper: best checkpoint on the test split, metrics from the CSV logger.


def evaluate(stage, decoding, out_json):
    global RESUME_NEEDED
    if MODE != "full" or RESUME_NEEDED or not T.stage_done(STATE, "train") or T.stage_done(STATE, stage):
        return json.load(open(out_json)) if os.path.isfile(out_json) else None
    if hours_left() < MIN_EVAL_H:
        RESUME_NEEDED = stage
        return None
    best = T.best_checkpoint(RUN_DIR)
    out_dir = os.path.join(OUT, f"eval_{stage}")
    shutil.rmtree(out_dir, ignore_errors=True)
    P.run(T.eval_command(best, DATA, SID, out_dir, decoding["beam"], decoding["constrained"], SEED,
                         extra=EVAL_EXTRA),
          os.path.join(LOGS, f"{stage}.log"),
          timeout_s=START + SESSION_LIMIT_H * 3600 - 600 - time.time())
    metrics = T.read_metrics_csv(os.path.join(out_dir, "csv", "version_0", "metrics.csv"))
    result = {"run": RUN, "split": "testing", "checkpoint": os.path.relpath(best, OUT),
              "beam": decoding["beam"], "constrained": decoding["constrained"], "metrics": metrics,
              "eval_extra": EVAL_EXTRA, "git_commit": GIT_COMMIT}
    if stage == "beam10":
        result["gate"] = {**T.gate_check(metrics), "applies": RUN == "clean"}
    json.dump(result, open(out_json, "w"), indent=1)
    T.mark_stage(STATE, stage, done=True, session=SESSION)
    T.save_state(STATE_PATH, STATE)
    snapshot()
    return result


# %%
# Test evaluation, repo default decoding (beam 10, unconstrained) -> metrics.json, gate.
M10 = evaluate("beam10", T.PRIMARY_DECODING, os.path.join(OUT, "metrics.json"))
if M10:
    print(f"beam {M10['beam']}, constrained {M10['constrained']}:", M10["metrics"])
    g = M10["gate"]
    for k, r in g["metrics"].items():
        print(f"  {k}: {T.fmt(r['value'], '.4f')} (threshold {r['threshold']}) {'PASS' if r['pass'] else 'FAIL'}")
    print(f"REPRODUCTION GATE: {'PASS' if g['pass'] else 'FAIL'}"
          + ("" if g["applies"] else " (the gate applies to RUN='clean' only)"))

# %%
# Secondary evaluation (not used for the gate): beam 20 + constrained decoding.
M20 = evaluate("beam20_constrained", T.SECONDARY_DECODING,
               os.path.join(OUT, "metrics_beam20_constrained.json"))
if M20:
    print(f"beam {M20['beam']}, constrained {M20['constrained']}:", M20["metrics"])

# %%
# SUMMARY
snapshot()
if MODE == "full":
    T.save_state(STATE_PATH, STATE)
print("output files:")
for entry in sorted(os.listdir(OUT)):
    path = os.path.join(OUT, entry)
    if os.path.isdir(path):
        print(f"  {entry + '/':34s} {sum(len(fs) for _, _, fs in os.walk(path))} files")
    else:
        print(f"  {entry:34s} {os.path.getsize(path) / 1e6:10.2f} MB")
results = {
    "tests": {"pass": True, "detail": TESTS},
    "input": {"pass": True, "detail": f"{PREPARED} | SID sha256 {SID_SHA256[:12]} | data {T.RUNS[RUN]}"},
}
if MODE == "profile":
    for vname, r in PROFILE["summary"].items():
        wc = r["worst_case"] or {}
        results[f"profile_{vname}"] = {
            "pass": r["s_per_opt_step"] is not None,
            "detail": PROFILE["variants"][vname].get("error") or
            f"{T.fmt(r['s_per_opt_step'], '.2f')} s/step | x{T.fmt(r['speedup_vs_baseline'], '.2f')} | "
            f"host {T.fmt(r['host_share'] and 100 * r['host_share'], '.1f')}% | peak "
            f"{T.fmt(r['peak_gpu_mem_allocated_gb'], '.2f')} GB | worst case "
            f"{T.fmt(wc.get('peak_gpu_mem_allocated_gb'), '.2f')} GB {wc.get('ok', wc.get('skipped', ''))}"}
elif MODE == "smoke":
    m = SMOKE["measured"]
    proj = " | ".join(f"{p['opt_steps'] // 1000}k: {p['total_h']:.1f} h" for p in SMOKE["projections"])
    results["smoke"] = {"pass": m["global_step"] == SMOKE_STEPS and SMOKE["opt_steps_per_s_used"] is not None,
                        "detail": f"{m['global_step']} steps | {T.fmt(SMOKE['opt_steps_per_s_used'])} steps/s | "
                                  f"{T.fmt(SMOKE['seconds_per_validation'], '.0f')} s/validation | peak GPU "
                                  f"{m['peak_gpu_mem_reserved_gb']} GB reserved | {proj}"}
else:
    tr = STATE.get("stages", {}).get("train", {})
    results["training"] = {"pass": T.stage_done(STATE, "train"),
                           "detail": f"stop reason {tr.get('stop_reason', 'not finished')}, "
                                     f"optimizer step {tr.get('global_step', '-')}"}
    for key, M in (("eval_beam10", M10), ("eval_beam20_constrained", M20)):
        results[key] = {"pass": M is not None, "detail": "not run" if M is None else
                        f"beam {M['beam']} constrained {M['constrained']}: recall@10 "
                        f"{T.fmt(M['metrics'].get('recall@10'), '.4f')} "
                        f"ndcg@10 {T.fmt(M['metrics'].get('ndcg@10'), '.4f')}"}
    if M10 and RUN == "clean":
        results["gate"] = {"pass": M10["gate"]["pass"],
                           "detail": "recall@10 >= 0.045 AND ndcg@10 >= 0.024 (beam 10, unconstrained)"}
print(f"RUN {RUN} | MODE {MODE} | session {SESSION} | commit {GIT_COMMIT[:7]} | "
      f"TRAIN_EXTRA {TRAIN_EXTRA} | EVAL_EXTRA {EVAL_EXTRA}")
print(P.summary_block(results))
if RESUME_NEEDED:
    print(f"RESUME NEEDED: stage '{RESUME_NEEDED}' continues in the next session. Save this version, "
          "attach its output as input (Add Input -> Your Work -> this notebook) and run again.")
print(f"wall clock {(time.time() - START) / 3600:.2f} h")
