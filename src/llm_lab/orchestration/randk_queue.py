"""Random-loop-position SFT queue.

Waits for the broad MC evaluation, then:
  1. LoRA SFT with exit depth k ~ U[1,8] (Recurloop forward takes depth=)
  2. merge + soup alpha=0.25 (same recipe as stage3)
  3. GSM8K-100 at depth 8 / 12 / 16 (+ raw adapter at 8 as a collapse check)

Writes RANDK DONE to runs/logs/randk.log for the next queue stage.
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
MARKER = os.path.join(LOGS, "broad_eval.log")
LOG = os.path.join(LOGS, "randk.log")
SYNTH = os.path.join(ROOT, "data", "synthesis")
BASE = os.path.join(ROOT, "models", "base", "Recurloop", "Recurloop-766M")
ADAPTER = os.path.join(ROOT, "runs", "legacy_2026-12-05", "sft", "recurloop_sft_randk")
MERGED = os.path.join(ROOT, "models", "derived", "Recurloop-766M", "Recurloop-766M-randk")
SOUP = os.path.join(ROOT, "models", "Recurloop-766M-soup-randk-0.25")
RES = os.path.join(ROOT, "runs", "eval_results")


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def read_log(path: str) -> str:
    raw = open(path, "rb").read()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16", "ignore")
    return raw.decode("utf-8", "ignore")


def run(cmd, cwd=ROOT):
    log("run: " + " ".join(os.path.basename(c) for c in cmd))
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "HF_HUB_OFFLINE": "1"}
    rc = subprocess.call(cmd, cwd=cwd, env=env)
    log(f"exit={rc}")
    return rc


def main() -> None:
    log("waiting for BROAD EVAL DONE")
    while True:
        if os.path.exists(MARKER):
            if "BROAD EVAL DONE" in read_log(MARKER):
                break
        time.sleep(30)

    log("starting random-k SFT")
    run([PY, os.path.join(ROOT, "src", "llm_lab", "midtrain", "train_randk.py"),
         "--model", BASE,
         "--data", os.path.join(SYNTH, "generated", "gen_stage3_cot.jsonl"),
         "--output_dir", ADAPTER,
         "--rank", "16", "--lr", "1e-4", "--max_steps", "60", "--max_length", "320",
         "--kmin", "1", "--kmax", "8"])

    run([PY, os.path.join(ROOT, "src", "llm_lab", "posttrain", "sft", "merge_lora.py"), "--base", BASE,
         "--adapter", ADAPTER, "--out", MERGED])
    run([PY, os.path.join(ROOT, "src", "llm_lab", "posttrain", "sft", "soup.py"), "--base", BASE,
         "--tuned", MERGED, "--alpha", "0.25", "--out", SOUP])

    repo = os.path.join(ROOT, "repos", "Recurloop")
    for tag, model, depth in [
        ("randk", MERGED, 8),
        ("randk-soup", SOUP, 8),
        ("randk-soup", SOUP, 12),
        ("randk-soup", SOUP, 16),
    ]:
        run([PY, "-m", "evaluation.public_eval", "--model", model,
             "--task", "gsm8k", "--limit", "100", "--depth", str(depth),
             "--passes", "2", "--output", os.path.join(RES, f"{tag}_d{depth}.json")],
            cwd=repo)

    log("RANDK DONE")


if __name__ == "__main__":
    main()

