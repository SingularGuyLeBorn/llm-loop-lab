"""Direct (no-wait) runner for E1b loop-count jitter (passes ~ U{1,2,3} vs fixed 2)."""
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
LOG = os.path.join(LOGS, "loop_pjit.log")
SYNTH = os.path.join(ROOT, "data", "synthesis")
BASE = os.path.join(ROOT, "models", "base", "Recurloop", "Recurloop-766M")
EXP = os.path.join(ROOT, "runs", "legacy_2026-12-05", "midtrain", "loop_pjit")
RES = os.path.join(ROOT, "runs", "eval_results")
REPO = os.path.join(ROOT, "repos", "Recurloop")
DATA = os.path.join(SYNTH, "generated", "gen_stage3_cot.jsonl")

ARMS = [("ctrl_p2", 2, 2), ("pjit", 1, 3)]
EVAL_PASSES = [2, 3, 1]


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(cmd, cwd=ROOT) -> int:
    log("run: " + " ".join(os.path.basename(c) for c in cmd))
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "HF_HUB_OFFLINE": "1"}
    rc = subprocess.call(cmd, cwd=cwd, env=env)
    log(f"exit={rc}")
    return rc


def main() -> None:
    os.makedirs(EXP, exist_ok=True)
    log("starting E1b passes-jitter study (ctrl_p2 vs pjit U{1,2,3})")
    try:
        for name, pmin, pmax in ARMS:
            adapter = os.path.join(EXP, name, "adapter")
            merged = os.path.join(EXP, name, "merged")
            soup = os.path.join(EXP, name, "soup025")
            os.makedirs(adapter, exist_ok=True)
            log(f"=== arm {name}: passes [{pmin},{pmax}] depth 8 ===")
            rc = run([
                PY, os.path.join(ROOT, "src", "llm_lab", "midtrain", "train_randk.py"),
                "--model", BASE, "--data", DATA, "--output_dir", adapter,
                "--rank", "16", "--lr", "1e-4", "--max_steps", "60",
                "--max_length", "320", "--pos_mode", "all",
                "--kmin", "8", "--kmax", "8",
                "--passes_min", str(pmin), "--passes_max", str(pmax),
            ])
            if rc != 0:
                log(f"arm {name} train failed (rc={rc}); skipping eval")
                continue
            run([PY, os.path.join(ROOT, "src", "llm_lab", "posttrain", "sft", "merge_lora.py"), "--base", BASE, "--adapter", adapter, "--out", merged])
            run([PY, os.path.join(ROOT, "src", "llm_lab", "posttrain", "sft", "soup.py"), "--base", BASE, "--tuned", merged, "--alpha", "0.25", "--out", soup])
            for p in EVAL_PASSES:
                out = os.path.join(RES, f"pjit_{name}_p{p}.json")
                run([
                    PY, "-m", "evaluation.public_eval",
                    "--model", soup, "--task", "gsm8k", "--limit", "100",
                    "--depth", "8", "--passes", str(p), "--output", out,
                ], cwd=REPO)
            log(f"arm {name} done")
    finally:
        log("PJIT DONE")


if __name__ == "__main__":
    main()
