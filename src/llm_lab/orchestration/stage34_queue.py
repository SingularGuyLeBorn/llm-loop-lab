"""Stage-3 + stage-4 format-mixed SFT.

Motivation: the stage-3-only format experiment tests whether the MATH500 drop
is purely an answer-format artifact.  This arm adds the leak-checked stage-4
MATH500-skill data (8,860 math rows, 37 families) on top of stage-3, keeping a
50/50 local mix and the 50/50 GSM8K/Minerva answer format.  It tests the next
question: if format alone is not enough, does broader math data recover MATH500
without losing GSM8K?

Waits for HOLDOUT DONE (strict held-out replication) so the GPU stays serial.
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

import os
import subprocess
import time

# ROOT is defined by the bootstrap block above
PY = os.path.join(ROOT, "envs", "recurloop", "Scripts", "python.exe")
LOGS = os.path.join(ROOT, "runs", "logs")
LOG = os.path.join(LOGS, "stage34.log")
HOLDOUT = os.path.join(LOGS, "holdout.log")
SYNTH = os.path.join(ROOT, "data", "synthesis")
BASE = os.path.join(ROOT, "models", "base", "Recurloop", "Recurloop-766M")
EXP = os.path.join(ROOT, "runs", "sft", "stage34_formatmix")
RES = os.path.join(ROOT, "runs", "eval_results")
REPO = os.path.join(ROOT, "repos", "Recurloop")
DATA = os.path.join(SYNTH, "generated", "gen_stage34_formatmix.jsonl")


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
    log("waiting for HOLDOUT DONE")
    while "HOLDOUT DONE" not in read_log(HOLDOUT):
        time.sleep(30)

    log("holdout done; training stage34-formatmix")
    status = "OK"
    try:
        adapter = os.path.join(EXP, "adapter")
        merged = os.path.join(EXP, "merged")
        soup = os.path.join(EXP, "soup025")
        os.makedirs(adapter, exist_ok=True)
        rc = run([PY, os.path.join(ROOT, "src", "llm_lab", "posttrain", "sft", "train_synth.py"),
                  "--model", BASE, "--data", DATA, "--output_dir", adapter,
                  "--rank", "16", "--lr", "1e-4", "--max_steps", "60",
                  "--max-length", "320"])
        if rc != 0:
            status = f"TRAIN_FAIL(rc={rc})"
            log(f"stage34 train failed (rc={rc}); releasing downstream")
            return
        run([PY, os.path.join(ROOT, "src", "llm_lab", "posttrain", "sft", "merge_lora.py"), "--base", BASE,
             "--adapter", adapter, "--out", merged])
        run([PY, os.path.join(ROOT, "src", "llm_lab", "posttrain", "sft", "soup.py"), "--base", BASE,
             "--tuned", merged, "--alpha", "0.25", "--out", soup])

        run([PY, "-m", "evaluation.public_eval", "--model", soup,
             "--task", "gsm8k", "--limit", "100", "--depth", "8", "--passes", "2",
             "--output", os.path.join(RES, "stage34fmt_gsm8k100.json")], cwd=REPO)
        run([PY, "-m", "evaluation.public_eval", "--model", soup,
             "--task", "math500", "--limit", "100", "--depth", "8", "--passes", "2",
             "--output", os.path.join(RES, "stage34fmt_math500.json")], cwd=REPO)
    finally:
        log(f"STAGE34 STATUS={status}")
        log("STAGE34 DONE")


if __name__ == "__main__":
    main()
