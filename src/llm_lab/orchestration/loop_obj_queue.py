"""Loop post-training objective sweep.

Waits for the broad MC evaluation, then runs a matched 2x2 (+ final-only
control) study on Recurloop-766M:

  position coverage: all tokens vs random solution positions
  exit distribution: fixed depth 8 vs jittered depth U{1..8}

All arms use the same data, LoRA rank, lr, steps and seed.  Each adapter is
merged, souped at alpha=0.25 (the project's usable recipe), and evaluated on
GSM8K-100 at depth 8 and 16.  Depth 16 is the retention/extrapolation test:
training never goes above depth 8.

Writes LOOPOBJ DONE and RANDK DONE so the MiniCPM pipeline can follow.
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

import json
import os
import subprocess
import time

# ROOT is defined by the bootstrap block above
PY = os.path.join(ROOT, "envs", "recurloop", "Scripts", "python.exe")
LOGS = os.path.join(ROOT, "runs", "logs")
LOG = os.path.join(LOGS, "loop_obj.log")
PASSES = os.path.join(LOGS, "passes_sweep.log")
RANDK = os.path.join(LOGS, "randk.log")
SYNTH = os.path.join(ROOT, "data", "synthesis")
BASE = os.path.join(ROOT, "models", "base", "Recurloop", "Recurloop-766M")
EXP = os.path.join(ROOT, "runs", "legacy_2026-12-05", "midtrain", "loop_objective")
RES = os.path.join(ROOT, "runs", "eval_results")
REPO = os.path.join(ROOT, "repos", "Recurloop")
DATA = os.path.join(SYNTH, "generated", "gen_stage3_cot.jsonl")

# name, pos_mode, pos_samples, kmin, kmax
ARMS = [
    ("all_fixed",     "all",    0,  8, 8),
    ("final_fixed",   "final",  0,  8, 8),
    ("random_fixed",  "random", 16, 8, 8),
    ("all_jitter8",   "all",    0,  1, 8),
    ("random_jitter8", "random", 16, 1, 8),
]
DEPTHS = [8, 16]


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def read_log(path: str) -> str:
    if not os.path.exists(path):
        return ""
    raw = open(path, "rb").read()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16", "ignore")
    return raw.decode("utf-8", "ignore")


def run(cmd, cwd=ROOT) -> int:
    log("run: " + " ".join(os.path.basename(c) for c in cmd))
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "HF_HUB_OFFLINE": "1"}
    rc = subprocess.call(cmd, cwd=cwd, env=env)
    log(f"exit={rc}")
    return rc


def main() -> None:
    os.makedirs(EXP, exist_ok=True)
    log("waiting for PASSES SWEEP DONE")
    while "PASSES SWEEP DONE" not in read_log(PASSES):
        time.sleep(30)

    log("passes sweep done; starting loop-objective sweep")
    for name, pos_mode, pos_samples, kmin, kmax in ARMS:
        adapter = os.path.join(EXP, name, "adapter")
        merged = os.path.join(EXP, name, "merged")
        soup = os.path.join(EXP, name, "soup025")
        os.makedirs(adapter, exist_ok=True)
        log(f"=== arm {name}: pos={pos_mode} n={pos_samples} k=[{kmin},{kmax}] ===")
        rc = run([PY, os.path.join(ROOT, "src", "llm_lab", "midtrain", "train_randk.py"),
                  "--model", BASE, "--data", DATA, "--output_dir", adapter,
                  "--rank", "16", "--lr", "1e-4", "--max_steps", "60",
                  "--max_length", "320", "--pos_mode", pos_mode,
                  "--pos_samples", str(pos_samples), "--final_tokens", "8",
                  "--kmin", str(kmin), "--kmax", str(kmax),
                  "--passes_min", "2", "--passes_max", "2"])
        if rc != 0:
            log(f"arm {name} train failed; skipping")
            continue
        run([PY, os.path.join(ROOT, "src", "llm_lab", "posttrain", "sft", "merge_lora.py"), "--base", BASE,
             "--adapter", adapter, "--out", merged])
        run([PY, os.path.join(ROOT, "src", "llm_lab", "posttrain", "sft", "soup.py"), "--base", BASE,
             "--tuned", merged, "--alpha", "0.25", "--out", soup])
        for depth in DEPTHS:
            out = os.path.join(RES, f"loopobj_{name}_d{depth}.json")
            run([PY, "-m", "evaluation.public_eval", "--model", soup,
                 "--task", "gsm8k", "--limit", "100", "--depth", str(depth),
                 "--passes", "2", "--output", out], cwd=REPO)
        log(f"arm {name} done")

    log("LOOPOBJ DONE")
    with open(RANDK, "a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%H:%M:%S')}] LOOPOBJ DONE -> RANDK DONE\n")
        f.write(f"[{time.strftime('%H:%M:%S')}] RANDK DONE\n")


if __name__ == "__main__":
    main()
