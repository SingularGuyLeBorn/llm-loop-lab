"""Loop-count jitter (passes) experiment.

Motivation: the Recurloop checkpoint is trained at passes=2.  The model is
already depth-robust (depth 8/12/16 = 62/63/62%), so random *depth* training has
no failure mode to fix.  The remaining loop axis is the time axis: passes=1
disables the feedback pass, passes=3 adds one more.  If passes=1 or 3 degrades,
training with passes ~ U{1,2,3} is the actionable intervention (Zhou et al.,
arXiv:2610.19768, Jitter-8; Parcae 2026).

Two matched arms (same data / rank / lr / steps / seed):

  ctrl: passes=2 fixed
  pjit: passes ~ U{1,2} per micro-batch

p=3 was flat in the zero-shot scan (-3pp), so jitter only covers the failing
side (p=1) and the in-distribution side (p=2).  Training on p=3 would spend
1/3 of the budget on a mode that already works and dilute p=2 retention.

Both are merged and souped at alpha=0.25, then evaluated on GSM8K-100 at
passes 1, 2 and 3 (depth 8).  passes=2 is in-distribution; 1 and 3 are the
extrapolation / efficiency points.

Waits for FORMAT DONE so it never overlaps the format-mix training.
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
LOG = os.path.join(LOGS, "loop_pjit.log")
FORMAT = os.path.join(LOGS, "format.log")
SYNTH = os.path.join(ROOT, "data", "synthesis")
BASE = os.path.join(ROOT, "models", "base", "Recurloop", "Recurloop-766M")
EXP = os.path.join(ROOT, "runs", "legacy_2026-12-05", "midtrain", "loop_pjit")
RES = os.path.join(ROOT, "runs", "eval_results")
REPO = os.path.join(ROOT, "repos", "Recurloop")
DATA = os.path.join(SYNTH, "generated", "gen_stage3_cot.jsonl")

ARMS = [
    ("ctrl_p2", 2, 2),
    ("pjit", 1, 2),
]
EVAL_PASSES = [2, 1, 3]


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
    broad_log = os.path.join(LOGS, "broad_eval.log")
    log("waiting for BROAD EVAL DONE (Plan A serial chain)")
    while "BROAD EVAL DONE" not in read_log(broad_log):
        time.sleep(30)

    log("format done; starting passes-jitter study")
    for name, pmin, pmax in ARMS:
        adapter = os.path.join(EXP, name, "adapter")
        merged = os.path.join(EXP, name, "merged")
        soup = os.path.join(EXP, name, "soup025")
        os.makedirs(adapter, exist_ok=True)
        log(f"=== arm {name}: passes [{pmin},{pmax}] depth 8 ===")
        rc = run([PY, os.path.join(ROOT, "src", "llm_lab", "midtrain", "train_randk.py"),
                  "--model", BASE, "--data", DATA, "--output_dir", adapter,
                  "--rank", "16", "--lr", "1e-4", "--max_steps", "60",
                  "--max_length", "320", "--pos_mode", "all",
                  "--kmin", "8", "--kmax", "8",
                  "--passes_min", str(pmin), "--passes_max", str(pmax)])
        if rc != 0:
            log(f"arm {name} train failed; skipping")
            continue
        run([PY, os.path.join(ROOT, "src", "llm_lab", "posttrain", "sft", "merge_lora.py"), "--base", BASE,
             "--adapter", adapter, "--out", merged])
        run([PY, os.path.join(ROOT, "src", "llm_lab", "posttrain", "sft", "soup.py"), "--base", BASE,
             "--tuned", merged, "--alpha", "0.25", "--out", soup])
        for p in EVAL_PASSES:
            out = os.path.join(RES, f"pjit_{name}_p{p}.json")
            run([PY, "-m", "evaluation.public_eval", "--model", soup,
                 "--task", "gsm8k", "--limit", "100", "--depth", "8",
                 "--passes", str(p), "--output", out], cwd=REPO)
        log(f"arm {name} done")

    log("PJIT DONE")


if __name__ == "__main__":
    main()
