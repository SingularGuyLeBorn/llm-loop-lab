"""Train Recurloop-766M on Stage-5 competition-math formatmix data, soup alpha=0.25,
and evaluate on official public_eval GSM8K-100 & MATH500-100.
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
SYNTH = os.path.join(ROOT, "data", "synthesis")
BASE = os.path.join(ROOT, "models", "base", "Recurloop", "Recurloop-766M")
REPO = os.path.join(ROOT, "repos", "Recurloop")
RES = os.path.join(ROOT, "runs", "eval_results")


def run(cmd, cwd=ROOT) -> int:
    print(f"[{time.strftime('%H:%M:%S')}] run: {' '.join(cmd)}", flush=True)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "HF_HUB_OFFLINE": "1"}
    rc = subprocess.call(cmd, cwd=cwd, env=env)
    print(f"[{time.strftime('%H:%M:%S')}] exit={rc}", flush=True)
    return rc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(SYNTH, "generated", "gen_stage5_formatmix.jsonl"))
    ap.add_argument("--tag", default="stage5fmt_s60")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--alpha", type=float, default=0.25)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    a = ap.parse_args()

    exp = os.path.join(ROOT, "runs", "legacy_2026-12-05", "sft", a.tag)
    adapter = os.path.join(exp, "adapter")
    merged = os.path.join(exp, "merged")
    soup = os.path.join(exp, f"soup{int(round(a.alpha*100)):03d}")
    os.makedirs(adapter, exist_ok=True)

    rc = run([PY, os.path.join(ROOT, "src", "llm_lab", "posttrain", "sft", "train_synth.py"),
              "--model", BASE, "--data", a.data, "--output_dir", adapter,
              "--rank", str(a.rank), "--lr", str(a.lr),
              "--max_steps", str(a.steps), "--max-length", "384"])
    if rc != 0:
        sys.exit(rc)
    rc = run([PY, os.path.join(ROOT, "src", "llm_lab", "posttrain", "sft", "merge_lora.py"),
              "--base", BASE, "--adapter", adapter, "--out", merged])
    if rc != 0:
        sys.exit(rc)
    rc = run([PY, os.path.join(ROOT, "src", "llm_lab", "posttrain", "sft", "soup.py"),
              "--base", BASE, "--tuned", merged, "--alpha", str(a.alpha), "--out", soup])
    if rc != 0:
        sys.exit(rc)

    run([PY, "-m", "evaluation.public_eval", "--model", soup,
         "--task", "gsm8k", "--limit", "100", "--depth", "8", "--passes", "2",
         "--output", os.path.join(RES, f"{a.tag}_gsm8k100.json")], cwd=REPO)
    run([PY, "-m", "evaluation.public_eval", "--model", soup,
         "--task", "math500", "--limit", "100", "--depth", "8", "--passes", "2",
         "--output", os.path.join(RES, f"{a.tag}_math500.json")], cwd=REPO)


if __name__ == "__main__":
    main()
