"""Wait for the confirm experiment, run the training-free-loop exploration,
then hand the GPU back to the alpha sweep.

The TFL run is a mechanism check (does damped inference-time looping preserve
accuracy where naive looping collapses?) on a *base* LM with real raw-text
MCQ ability. MiniCPM5-1B was rejected: it is a hybrid-reasoning chat model and
scores at chance under public_eval-style continuation scoring.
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
CONFIRM = os.path.join(LOGS, "confirm_experiment.log")
TFL = os.path.join(ROOT, "src", "llm_lab", "pretrain", "training_free_loop", "run_tfl.py")
MODEL = os.path.join(ROOT, "models", "base", "Qwen", "Qwen2.5", "Qwen2.5-1.5B")
WEIGHTS = os.path.join(MODEL, "model.safetensors")
OUT = os.path.join(ROOT, "src", "llm_lab", "pretrain", "training_free_loop", "results_qwen15b.json")
ALPHA = os.path.join(ROOT, "scripts", "eval", "alpha_sweep.ps1")


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(os.path.join(LOGS, "tfl_queue.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def read_log(path: str) -> str:
    """PowerShell Tee-Object writes UTF-16LE; Python-written logs are UTF-8."""
    raw = open(path, "rb").read()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16", "ignore")
    return raw.decode("utf-8", "ignore")


def main() -> None:
    log("waiting for ALL CONFIRM DONE")
    while True:
        if os.path.exists(CONFIRM):
            if "ALL CONFIRM DONE" in read_log(CONFIRM):
                break
        time.sleep(30)

    rc = 1
    log("waiting for Qwen2.5-1.5B weights")
    deadline = time.time() + 45 * 60
    while time.time() < deadline:
        if os.path.exists(WEIGHTS) and os.path.getsize(WEIGHTS) == 3_087_467_144:
            break
        time.sleep(20)
    size = os.path.getsize(WEIGHTS) if os.path.exists(WEIGHTS) else 0
    if size != 3_087_467_144:
        log(f"qwen weights incomplete ({size} bytes) -> skip TFL")
    else:
        log("confirm done -> training-free loop exploration (Qwen2.5-1.5B base)")
        cmd = [PY, TFL,
               "--model", MODEL,
               "--tasks", "arc_challenge,openbookqa,hellaswag",
               "--limit", "300", "--configs", "core", "--out", OUT]
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "HF_HUB_OFFLINE": "1"}
        rc = subprocess.call(cmd, cwd=ROOT, env=env)
        log(f"TFL exit={rc}")

    log("handing GPU back to alpha sweep")
    subprocess.Popen(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass",
                      "-File", ALPHA], cwd=ROOT,
                     stdout=open(os.path.join(LOGS, "alpha_sweep.out"), "a", encoding="utf-8"),
                     stderr=subprocess.STDOUT)
    log("done")


if __name__ == "__main__":
    main()

