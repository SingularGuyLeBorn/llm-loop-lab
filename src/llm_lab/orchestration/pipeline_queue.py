"""Wait for FORMAT DONE (Plan A), then run the post-training pipeline
on the Tier-1 small MiniCPM models one at a time (strictly serial, 16 GB card).

Also supports --tier tier2 / --no-wait for manual or chained Tier-2 runs.
Writes PIPELINE TIER1 DONE (or PIPELINE <TIER> DONE) in finally so downstream
queues never deadlock.
"""
from __future__ import annotations

# --- project root (self-locating; no drive-letter literals) -------------
from pathlib import Path as _Path
import sys as _sys
for _q in _Path(__file__).resolve().parents:
    if (_q / "pyproject.toml").is_file():
        ROOT = _q
        if str(_q / "src") not in _sys.path:
            _sys.path.insert(0, str(_q / "src"))
        break
else:
    raise RuntimeError("project root (pyproject.toml) not found")

import argparse
import os
import subprocess
import sys
import time

# ROOT is defined by the bootstrap block above
PY = os.path.join(ROOT, "envs", "recurloop", "Scripts", "python.exe")
RUNNER = os.path.join(ROOT, "src", "llm_lab", "posttrain", "pipeline", "run_all.py")
LOGS = os.path.join(ROOT, "runs", "logs")
LOG = os.path.join(LOGS, "pipeline_queue.log")
MARKER = os.path.join(LOGS, "format.log")
MARKER_TEXT = "FORMAT DONE"

# Each entry: (tag, path, trust_remote_code, extra_args)
TIERS = {
    "tier1": [
        ("minicpm5-1b",    os.path.join(ROOT, "models", "base", "openbmb", "MiniCPM-5", "MiniCPM5-1B"),    False, []),
        ("minicpm4-0.5b",  os.path.join(ROOT, "models", "base", "openbmb", "MiniCPM-4", "MiniCPM4-0.5B"),  True,  []),
    ],
    "tier2": [
        ("minicpm5-1b-base",    os.path.join(ROOT, "models", "base", "openbmb", "MiniCPM-5", "MiniCPM5-1B-Base"),        False, []),
        ("ouro-1.4b",           os.path.join(ROOT, "models", "base", "ByteDance", "Ouro", "Ouro-1.4B"),             True,  ["--max_length", "384"]),
        ("ouro-1.4b-thinking",  os.path.join(ROOT, "models", "base", "ByteDance", "Ouro", "Ouro-1.4B-Thinking"),    True,  ["--max_length", "384"]),
        ("hrm-text-1b",         os.path.join(ROOT, "models", "base", "sapientinc", "HRM", "HRM-Text-1B"),          True,  []),
        ("lfm3-1.7b-looped",    os.path.join(ROOT, "models", "base", "vaultpls", "LFM3", "LFM3-1.7B-Looped"),       True,  ["--max_length", "384"]),
    ],
}

CHAIN_LOGS = [
    "confirm_experiment.log", "alpha_sweep.log", "multibench.log",
    "passes_sweep.log", "diag_math500.log", "format.log",
    "pipeline_queue.log", "holdout.log", "stage34.log",
    "confirm600.log", "broad_eval.log", "loop_obj.log",
    "loop_pjit.log", "tfl.log",
]


def log(line: str) -> None:
    msg = f"[{time.strftime('%H:%M:%S')}] {line}"
    print(msg, flush=True)
    os.makedirs(LOGS, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def read_log(path: str) -> str:
    if not os.path.exists(path):
        return ""
    raw = open(path, "rb").read()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16", "ignore")
    return raw.decode("utf-8", "ignore")


def gpu_used_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True, timeout=30)
        return max(int(x.strip()) for x in out.strip().splitlines() if x.strip())
    except Exception:
        return 99999


def wait_gpu_idle(threshold_mib: int = 2500) -> None:
    """Require two consecutive idle readings to avoid racing a switching job."""
    streak = 0
    while streak < 2:
        used = gpu_used_mib()
        if used < threshold_mib:
            streak += 1
            if streak < 2:
                time.sleep(10)
        else:
            streak = 0
            time.sleep(20)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", choices=list(TIERS.keys()), default="tier1")
    ap.add_argument("--wait-log", default=MARKER)
    ap.add_argument("--wait-text", default=MARKER_TEXT)
    ap.add_argument("--no-wait", action="store_true")
    ap.add_argument("--eval-limit", type=int, default=100)
    a = ap.parse_args()

    done_tag = f"PIPELINE {a.tier.upper()} DONE"
    if not a.no_wait:
        log(f"[{a.tier}] waiting strictly for {a.wait_text!r} in {os.path.basename(a.wait_log)}")
        while a.wait_text not in read_log(a.wait_log):
            time.sleep(30)
        log(f"[{a.tier}] marker found; verifying GPU idle before launch")
        wait_gpu_idle()

    failures = []
    try:
        log(f"[{a.tier}] starting serial model pipeline queue")
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "HF_HUB_OFFLINE": "1"}
        for tag, path, trust, extra in TIERS[a.tier]:
            if not os.path.isdir(path):
                log(f"skip {tag}: missing {path}")
                continue
            cmd = [
                PY, RUNNER,
                "--model", path,
                "--tag", tag,
                "--eval_limit", str(a.eval_limit),
                "--data_hard", os.path.join(ROOT, "data", "synthesis", "generated", "gen_stage3_hard.jsonl"),
                *extra,
            ]
            if trust:
                cmd.append("--trust_remote_code")
            log(f"run {tag}: {' '.join(cmd)}")
            rc = subprocess.call(cmd, cwd=ROOT, env=env)
            log(f"{tag} exit={rc}")
            if rc != 0:
                failures.append((tag, rc))
                log(f"warning: {tag} failed (rc={rc}); continuing to next model")
            time.sleep(5)
    finally:
        status = "OK" if not failures else f"PARTIAL_FAIL({failures})"
        log(f"[{a.tier}] STATUS={status}")
        log(done_tag)
        if a.tier == "tier1":
            log("PIPELINE QUEUE DONE")


if __name__ == "__main__":
    main()
