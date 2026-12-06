"""Strict held-out replication on GSM8K items 400-599.

All earlier evals used indices <= 399 (first 100, plus odd indices up to 399).
This queue evaluates a genuinely unseen 200-item slice for base and soup2 with
the official prompt/scoring, then runs a paired McNemar test on per-case
outcomes.

Waits for PJIT DONE so the GPU chain stays serial: the format-mix arm runs
first, then the passes-jitter study, then this strict holdout.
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
import math
import os
import subprocess
import time

# ROOT is defined by the bootstrap block above
PY = os.path.join(ROOT, "envs", "recurloop", "Scripts", "python.exe")
LOGS = os.path.join(ROOT, "runs", "logs")
LOG = os.path.join(LOGS, "holdout.log")
PIPE = os.path.join(LOGS, "pipeline_queue.log")
EVAL = os.path.join(ROOT, "src", "llm_lab", "eval", "analysis", "eval_slice.py")
DIAG = os.path.join(ROOT, "src", "llm_lab", "eval", "analysis", "diag_math500_format.py")
VERDICT = os.path.join(ROOT, "src", "llm_lab", "eval", "analysis", "math500_verdict.py")
RES = os.path.join(ROOT, "runs", "eval_results")
BASE = os.path.join(ROOT, "models", "base", "Recurloop", "Recurloop-766M")
SOUP = os.path.join(ROOT, "models", "Recurloop-766M-soup2-0.25-0.25")
FORMAT_SOUP = os.path.join(ROOT, "runs", "legacy_2026-12-05", "sft", "format_mix", "mixed", "soup025")
START, END = 400, 600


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


def run(cmd) -> int:
    log("run: " + " ".join(os.path.basename(c) for c in cmd))
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "HF_HUB_OFFLINE": "1"}
    rc = subprocess.call(cmd, cwd=ROOT, env=env)
    log(f"exit={rc}")
    return rc


def mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def main() -> None:
    log("waiting for PIPELINE TIER1 DONE (Plan A)")
    while "PIPELINE TIER1 DONE" not in read_log(PIPE):
        time.sleep(30)

    # Mechanism check: does the stage3 format-mixed soup actually emit
    # Minerva/boxed answers on MATH500?  This distinguishes "format learned
    # but reasoning weak" from "format training failed".
    if os.path.isdir(FORMAT_SOUP):
        run([PY, DIAG, "--model", FORMAT_SOUP, "--limit", "15",
             "--depth", "8", "--passes", "2",
             "--out", os.path.join(RES, "diag_math500_formatmix.jsonl")])
    else:
        log(f"warning: {FORMAT_SOUP} missing; skipping format diag")

    log(f"format done; strict held-out GSM8K [{START},{END})")
    paths = {}
    for tag, model in (("base", BASE), ("soup2", SOUP)):
        out = os.path.join(RES, f"holdout_{tag}_{START}_{END}.json")
        paths[tag] = out
        run([PY, EVAL, "--model", model, "--task", "gsm8k",
             "--start", str(START), "--end", str(END),
             "--depth", "8", "--passes", "2", "--out", out])

    try:
        rows = {t: {r["idx"]: r["ok"] for r in json.load(open(p))["cases"]}
                for t, p in paths.items()}
        common = sorted(set(rows["base"]) & set(rows["soup2"]))
        b = sum(1 for i in common if not rows["base"][i] and rows["soup2"][i])
        c = sum(1 for i in common if rows["base"][i] and not rows["soup2"][i])
        nb = sum(rows["base"][i] for i in common)
        ns = sum(rows["soup2"][i] for i in common)
        p = mcnemar(b, c)
        log(f"PAIRED n={len(common)} base={nb}/{len(common)} "
            f"soup2={ns}/{len(common)} b(soup-only)={b} c(base-only)={c} "
            f"mcnemar_p={p:.4f}")
    except Exception as e:
        log(f"paired analysis failed: {e}")

    if os.path.exists(VERDICT):
        run([PY, VERDICT])
    log("HOLDOUT DONE")


if __name__ == "__main__":
    main()
