"""Run the pilot's Kaggle notebooks through the Kaggle CLI.

    python scripts/kaggle_job.py push 00_prepare
    python scripts/kaggle_job.py push 01_train --set RUN=clean --set MODE=smoke
    python scripts/kaggle_job.py status 00_prepare
    python scripts/kaggle_job.py wait 00_prepare            # polls every 5 min
    python scripts/kaggle_job.py fetch 00_prepare           # outputs + log -> results/kaggle/<job>/
    python scripts/kaggle_job.py summary 00_prepare         # pilot checks from fetched files
    python scripts/kaggle_job.py log 00_prepare --tail 40   # last lines of the fetched log

A job is a folder ``kaggle/jobs/<job>/`` with ``kernel-metadata.json`` and the notebook named
in its ``code_file`` (written by ``kaggle/build_notebooks.py``). ``push`` uploads a staged copy
of that folder; ``--set KEY=VALUE`` rewrites a top-level ``KEY = ...`` assignment in the
notebook's code cells in that copy only (the repository files are not changed). An optional
``job_params.json`` in the job folder gives default ``--set`` values (e.g. the CPU variant
``00_prepare_cpu`` sets ``ACCELERATOR="cpu"``); ``--set`` on the command line wins. The
notebook's own ``metadata.kaggle`` (GPU/internet flags) is made to match the job metadata.

Authentication is left to the ``kaggle`` CLI (e.g. the KAGGLE_API_TOKEN environment
variable). This script never reads, prints or stores credentials.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Optional, Tuple

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JOBS_DIR = os.path.join(REPO_ROOT, "kaggle", "jobs")
RESULTS_DIR = os.path.join(REPO_ROOT, "results", "kaggle")

EXPECTED_COUNTS = {"users": 22363, "items": 12101, "interactions": 198502}
EXPECTED_SID_SHAPE = [4, 12101]
EXPECTED_FAKE_USERS = (220, 230)  # 1% of 22,363 users is about 224-226
POLL_SECONDS = 300


# ---------------------------------------------------------------------------------------
# Pure helpers (unit-tested in tests/pilot/test_kaggle_job.py)
# ---------------------------------------------------------------------------------------

def parse_set_args(items: List[str]) -> Dict[str, object]:
    """``["RUN=clean", "SNAPSHOT_EVERY_K=250"]`` -> ``{"RUN": "clean", "SNAPSHOT_EVERY_K": 250}``.

    A value that parses as a Python literal is used as such; anything else is a string.
    """
    out: Dict[str, object] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"--set expects KEY=VALUE, got {item!r}")
        key, raw = item.split("=", 1)
        key = key.strip()
        if not key.isidentifier():
            raise ValueError(f"invalid parameter name {key!r}")
        try:
            value = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            value = raw
        out[key] = value
    return out


def apply_overrides(notebook: Dict, overrides: Dict[str, object]) -> Dict:
    """Rewrite the first top-level ``KEY = ...`` line per key in the code cells.

    A trailing ``# comment`` on that line is kept. Raises KeyError if a key is not found.
    Returns a new notebook dict; the input is not modified.
    """
    nb = json.loads(json.dumps(notebook))
    remaining = dict(overrides)
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code" or not remaining:
            continue
        src = cell["source"]
        text = "".join(src) if isinstance(src, list) else src
        lines = text.split("\n")
        for i, line in enumerate(lines):
            m = re.match(r"^([A-Za-z_]\w*)(\s*=\s*)(.*)$", line)
            if not m or m.group(1) not in remaining:
                continue
            key = m.group(1)
            comment = ""
            cm = re.search(r"\s+#.*$", m.group(3))
            if cm:
                comment = cm.group(0)
            lines[i] = f"{key}{m.group(2)}{remaining.pop(key)!r}{comment}"
        new_text = "\n".join(lines)
        if isinstance(src, list):
            parts = new_text.split("\n")
            cell["source"] = [p + "\n" for p in parts[:-1]] + [parts[-1]]
        else:
            cell["source"] = new_text
    if remaining:
        raise KeyError(f"parameters not found in the notebook: {sorted(remaining)}")
    return nb


def sync_notebook_kaggle_metadata(notebook: Dict, meta: Dict) -> Dict:
    """Return a copy of ``notebook`` whose ``metadata.kaggle`` matches the job's
    ``kernel-metadata.json`` (GPU on/off, accelerator, internet)."""
    nb = json.loads(json.dumps(notebook))
    gpu = bool(meta.get("enable_gpu"))
    kaggle_meta = nb.setdefault("metadata", {}).setdefault("kaggle", {})
    kaggle_meta["isGpuEnabled"] = gpu
    kaggle_meta["isInternetEnabled"] = bool(meta.get("enable_internet", True))
    shape = meta.get("machine_shape") or ""
    kaggle_meta["accelerator"] = (shape[:1].lower() + shape[1:]) if (gpu and shape) else "none"
    return nb


def merged_overrides(job_params: Dict[str, object], cli: Dict[str, object]) -> Dict[str, object]:
    """Job defaults from ``job_params.json`` updated by command-line ``--set`` values."""
    out = dict(job_params)
    out.update(cli)
    return out


def classify_status(status: str) -> str:
    """Map a Kaggle kernel status (e.g. ``KernelWorkerStatus.COMPLETE``) to
    ``complete`` / ``error`` / ``running``."""
    s = str(status).lower()
    if "complete" in s:
        return "complete"
    if "error" in s or "cancel" in s or "fail" in s:
        return "error"
    return "running"


def parse_status_output(text: str) -> Tuple[str, Optional[str]]:
    """Parse ``kaggle kernels status`` output -> (status, failure message or None)."""
    status = None
    m = re.search(r'has status "([^"]*)"', text)
    if m:
        status = m.group(1)
    fm = re.search(r'Failure message: "(.*)"', text, re.S)
    if status is None:
        raise ValueError("could not parse kernel status from: " + text.strip()[-500:])
    return status, (fm.group(1) if fm else None)


def render_log(raw: str) -> str:
    """Kaggle kernel logs are a JSON list of ``{"stream_name", "time", "data"}`` entries;
    return the concatenated ``data`` text. Anything else is returned unchanged."""
    stripped = raw.strip()
    if not stripped.startswith("["):
        return raw
    try:
        entries = json.loads(stripped)
    except json.JSONDecodeError:
        # Some logs have a trailing comma before the closing bracket.
        try:
            entries = json.loads(re.sub(r",\s*\]\s*$", "]", stripped))
        except json.JSONDecodeError:
            return raw
    if not isinstance(entries, list):
        return raw
    return "".join(str(e.get("data", "")) for e in entries if isinstance(e, dict))


def tail_lines(text: str, n: int) -> str:
    return "\n".join(text.rstrip("\n").split("\n")[-n:])


def pytest_result(log_text: str) -> Optional[str]:
    """The last pytest summary line, e.g. ``123 passed, 2 skipped in 45.6s``."""
    found = re.findall(r"^[=\s]*(\d+ (?:passed|failed|error|errors|skipped)[^\n]*? in [\d.]+s)",
                       log_text, re.M)
    if found:
        return found[-1].strip()
    if re.search(r"no tests ran", log_text):
        return "no tests ran"
    return None


def check(label: str, ok: Optional[bool], detail: str) -> str:
    mark = {True: "OK  ", False: "FAIL", None: "??  "}[ok]
    return f"[{mark}] {label}: {detail}"


def prepare_checks(log_text: str, prepared: Optional[Dict]) -> List[str]:
    """Pilot checks for 00_prepare from its log and ``PREPARED_OK.json`` (or None)."""
    lines = []
    pr = pytest_result(log_text)
    lines.append(check("pytest tests/pilot", None if pr is None else
                       ("failed" not in pr and "error" not in pr), pr or "no pytest summary in the log"))
    if prepared is None:
        lines.append(check("PREPARED_OK.json", False, "not found in the fetched output"))
        return lines
    head = prepared.get("headline_clean", {})
    for key, expected in EXPECTED_COUNTS.items():
        got = head.get(key)
        lines.append(check(f"count {key}", None if got is None else int(got) == expected,
                           f"got {got if got is None else f'{int(got):,}'}, expected {expected:,}"))
    shape = prepared.get("counts_clean", {}).get("sid_table_shape")
    lines.append(check("SID table shape", None if shape is None else list(shape) == EXPECTED_SID_SHAPE,
                       f"got {shape}, expected {EXPECTED_SID_SHAPE}"))
    poison = prepared.get("poison", {})
    n_fake = poison.get("n_spam_users")
    lo, hi = EXPECTED_FAKE_USERS
    lines.append(check("fake users", None if n_fake is None else lo <= int(n_fake) <= hi,
                       f"got {n_fake}, expected ~226 ({lo}-{hi}); strategy="
                       f"{poison.get('target_strategy')}, seed={poison.get('seed')}"))
    for w in prepared.get("count_warnings") or []:
        lines.append(check("count warning", False, w))
    return lines


def find_file(root: str, name: str) -> Optional[str]:
    hits = []
    for dirpath, _, files in os.walk(root):
        if name in files:
            hits.append(os.path.join(dirpath, name))
    return min(hits, key=len) if hits else None


# ---------------------------------------------------------------------------------------
# Kaggle CLI wrappers
# ---------------------------------------------------------------------------------------

def job_dir(job: str) -> str:
    d = os.path.join(JOBS_DIR, job)
    if not os.path.isfile(os.path.join(d, "kernel-metadata.json")):
        raise SystemExit(f"unknown job {job!r}: {d}/kernel-metadata.json not found")
    return d


def load_meta(job: str) -> Dict:
    with open(os.path.join(job_dir(job), "kernel-metadata.json"), encoding="utf-8") as f:
        return json.load(f)


def kaggle_cli(args: List[str], capture: bool = True) -> subprocess.CompletedProcess:
    exe = shutil.which("kaggle")
    cmd = [exe] if exe else [sys.executable, "-m", "kaggle"]
    return subprocess.run(cmd + args, capture_output=capture, text=True)


def load_job_params(job: str) -> Dict[str, object]:
    path = os.path.join(job_dir(job), "job_params.json")
    if not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def cmd_push(job: str, sets: List[str], no_run: bool = False) -> int:
    meta = load_meta(job)
    overrides = merged_overrides(load_job_params(job), parse_set_args(sets))
    with tempfile.TemporaryDirectory(prefix=f"kaggle_{job}_") as stage:
        shutil.copy2(os.path.join(job_dir(job), "kernel-metadata.json"), stage)
        with open(os.path.join(job_dir(job), meta["code_file"]), encoding="utf-8") as f:
            nb = json.load(f)
        if overrides:
            nb = apply_overrides(nb, overrides)
            print("parameter overrides:", overrides)
        nb = sync_notebook_kaggle_metadata(nb, meta)
        with open(os.path.join(stage, meta["code_file"]), "w", encoding="utf-8") as f:
            json.dump(nb, f, indent=1, ensure_ascii=False)
        args = ["kernels", "push", "-p", stage]
        if meta.get("machine_shape"):
            args += ["--accelerator", meta["machine_shape"]]
        if no_run:
            args.append("--no-run")
        print(f"pushing {meta['id']} (accelerator={meta.get('machine_shape') or 'none (CPU)'}, "
              f"internet={meta.get('enable_internet')}, sources={meta.get('kernel_sources')})")
        r = kaggle_cli(args)
    print(r.stdout.strip())
    if r.returncode != 0 or "error" in r.stdout.lower():
        print(r.stderr.strip(), file=sys.stderr)
        return r.returncode or 1
    return 0


def get_status(job: str) -> Tuple[str, Optional[str]]:
    r = kaggle_cli(["kernels", "status", load_meta(job)["id"]])
    if r.returncode != 0:
        raise RuntimeError((r.stderr or r.stdout).strip())
    return parse_status_output(r.stdout)


def cmd_status(job: str) -> int:
    status, msg = get_status(job)
    print(f"{load_meta(job)['id']}: {status} -> {classify_status(status)}")
    if msg:
        print("failure message:", msg)
    return 0


def cmd_wait(job: str, interval: int = POLL_SECONDS, max_hours: float = 13.0) -> int:
    t0 = time.time()
    while True:
        try:
            status, msg = get_status(job)
        except RuntimeError as e:  # transient API/network errors: keep polling
            print(time.strftime("%H:%M:%S"), "status error:", e, flush=True)
            status, msg = "unknown", None
        state = classify_status(status)
        print(f"{time.strftime('%H:%M:%S')} [{(time.time() - t0) / 60:6.1f} min] {status}", flush=True)
        if state in ("complete", "error"):
            if msg:
                print("failure message:", msg)
            return 0 if state == "complete" else 2
        if time.time() - t0 > max_hours * 3600:
            print("gave up waiting after", max_hours, "h")
            return 3
        time.sleep(interval)


def results_dir(job: str) -> str:
    return os.path.join(RESULTS_DIR, job)


def rendered_log_path(job: str) -> str:
    return os.path.join(results_dir(job), "log.txt")


def cmd_fetch(job: str, pattern: Optional[str] = None) -> int:
    meta = load_meta(job)
    out = results_dir(job)
    os.makedirs(out, exist_ok=True)
    args = ["kernels", "output", meta["id"], "-p", out, "-o"]
    if pattern:
        args += ["--file-pattern", pattern]
    print(f"downloading {meta['id']} output -> {os.path.relpath(out, REPO_ROOT)}")
    r = kaggle_cli(args)
    print(tail_lines(r.stdout, 15))
    if r.returncode != 0:
        print(r.stderr.strip(), file=sys.stderr)
        return r.returncode
    slug = meta["id"].split("/")[1]
    raw_log = os.path.join(out, slug + ".log")
    if os.path.isfile(raw_log):
        with open(raw_log, encoding="utf-8", errors="replace") as f:
            text = render_log(f.read())
        with open(rendered_log_path(job), "w", encoding="utf-8") as f:
            f.write(text)
        print("log:", os.path.relpath(rendered_log_path(job), REPO_ROOT))
    else:
        print("WARNING: no log in the kernel output")
    return 0


def read_log(job: str) -> str:
    path = rendered_log_path(job)
    if not os.path.isfile(path):
        raise SystemExit(f"{path} not found: run fetch first")
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def cmd_log(job: str, tail: int) -> int:
    print(tail_lines(read_log(job), tail))
    return 0


def cmd_summary(job: str) -> int:
    log_text = read_log(job)
    root = results_dir(job)
    print(f"== summary: {job} ({os.path.relpath(root, REPO_ROOT)}) ==")
    if job.startswith("00_prepare"):
        path = find_file(root, "PREPARED_OK.json")
        prepared = None
        if path:
            with open(path, encoding="utf-8") as f:
                prepared = json.load(f)
        for line in prepare_checks(log_text, prepared):
            print(line)
        if prepared:
            print("\npoison manifest summary:")
            print(json.dumps(prepared.get("poison", {}), indent=2))
        gpu = find_file(root, "gpu_time.json")
        if gpu:
            with open(gpu, encoding="utf-8") as f:
                print("\ngpu_time.json:", json.dumps(json.load(f), indent=2))
    else:
        pr = pytest_result(log_text)
        if pr:
            print("pytest:", pr)
        path = find_file(root, "smoke_report.json")
        if path:
            with open(path, encoding="utf-8") as f:
                print(os.path.relpath(path, REPO_ROOT) + ":")
                print(json.dumps(json.load(f), indent=2))
        else:
            print("smoke_report.json not found in the fetched output")
        for name in ("metrics.json", "gate.json"):
            p = find_file(root, name)
            if p:
                with open(p, encoding="utf-8") as f:
                    print(f"\n{os.path.relpath(p, REPO_ROOT)}:\n{json.dumps(json.load(f), indent=2)}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("push")
    p.add_argument("job")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--no-run", action="store_true")
    p = sub.add_parser("status")
    p.add_argument("job")
    p = sub.add_parser("wait")
    p.add_argument("job")
    p.add_argument("--interval", type=int, default=POLL_SECONDS)
    p.add_argument("--max-hours", type=float, default=13.0)
    p = sub.add_parser("fetch")
    p.add_argument("job")
    p.add_argument("--file-pattern", default=None)
    p.add_argument("--no-summary", action="store_true")
    p = sub.add_parser("summary")
    p.add_argument("job")
    p = sub.add_parser("log")
    p.add_argument("job")
    p.add_argument("--tail", type=int, default=40)
    a = ap.parse_args(argv)
    if a.cmd == "push":
        return cmd_push(a.job, a.set, a.no_run)
    if a.cmd == "status":
        return cmd_status(a.job)
    if a.cmd == "wait":
        return cmd_wait(a.job, a.interval, a.max_hours)
    if a.cmd == "fetch":
        rc = cmd_fetch(a.job, a.file_pattern)
        if rc == 0 and not a.no_summary and os.path.isfile(rendered_log_path(a.job)):
            print()
            cmd_summary(a.job)
        return rc
    if a.cmd == "summary":
        return cmd_summary(a.job)
    if a.cmd == "log":
        return cmd_log(a.job, a.tail)
    return 1


if __name__ == "__main__":
    sys.exit(main())
