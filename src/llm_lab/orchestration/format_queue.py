"""Format-conditioned SFT experiment.

Waits for the MATH500 format diagnostic, then trains one adapter on the
format-mixed stage-3 CoT set (50% GSM8K-style, 50% Minerva-style), soups it at
alpha=0.25 (the project's usable recipe), and evaluates:

  * GSM8K-100  (depth 8, passes 2)  -- must not regress
  * MATH500-100(depth 8, passes 2)  -- official judge, boxed answers

If MATH500 rises while GSM8K holds, the earlier -7pp was a format artifact and
format conditioning is a real dual-bench gain.  Writes FORMAT DONE.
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
LOG = os.path.join(LOGS, "format.log")
DIAG = os.path.join(LOGS, "diag_math500.log")
SYNTH = os.path.join(ROOT, "data", "synthesis")
BASE = os.path.join(ROOT, "models", "base", "Recurloop", "Recurloop-766M")
EXP = os.path.join(ROOT, "runs", "legacy_2026-12-05", "sft", "format_mix")
RES = os.path.join(ROOT, "runs", "eval_results")
REPO = os.path.join(ROOT, "repos", "Recurloop")
DATA = os.path.join(SYNTH, "generated", "gen_stage3_cot_formatmix.jsonl")
SRC = os.path.join(SYNTH, "generated", "gen_stage3_cot.jsonl")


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
    log("waiting for DIAG DONE")
    while "DIAG DONE" not in read_log(DIAG):
        time.sleep(30)

    log("diag done; checking format-mixed data")
    status = "OK"
    try:
        if not (os.path.exists(DATA) and os.path.getsize(DATA) > 0):
            run([PY, os.path.join(ROOT, "src", "llm_lab", "data", "make_format_mix.py"),
                 "--input", SRC, "--out", DATA])
        else:
            log(f"reusing existing {DATA} ({os.path.getsize(DATA)} bytes)")

        adapter = os.path.join(EXP, "mixed", "adapter")
        merged = os.path.join(EXP, "mixed", "merged")
        soup = os.path.join(EXP, "mixed", "soup025")
        os.makedirs(adapter, exist_ok=True)
        rc = run([PY, os.path.join(ROOT, "src", "llm_lab", "posttrain", "sft", "train_synth.py"),
                  "--model", BASE, "--data", DATA, "--output_dir", adapter,
                  "--rank", "16", "--lr", "1e-4", "--max_steps", "60",
                  "--max-length", "320"])
        if rc != 0:
            status = f"TRAIN_FAIL(rc={rc})"
            log(f"format-mixed train failed (rc={rc}); releasing downstream")
            return
        run([PY, os.path.join(ROOT, "src", "llm_lab", "posttrain", "sft", "merge_lora.py"), "--base", BASE,
             "--adapter", adapter, "--out", merged])
        run([PY, os.path.join(ROOT, "src", "llm_lab", "posttrain", "sft", "soup.py"), "--base", BASE,
             "--tuned", merged, "--alpha", "0.25", "--out", soup])

        run([PY, "-m", "evaluation.public_eval", "--model", soup,
             "--task", "gsm8k", "--limit", "100", "--depth", "8", "--passes", "2",
             "--output", os.path.join(RES, "formatmixed_gsm8k100.json")], cwd=REPO)
        run([PY, "-m", "evaluation.public_eval", "--model", soup,
             "--task", "math500", "--limit", "100", "--depth", "8", "--passes", "2",
             "--output", os.path.join(RES, "formatmixed_math500.json")], cwd=REPO)
    finally:
        log(f"FORMAT STATUS={status}")
        log("FORMAT DONE")


if __name__ == "__main__":
    main()
