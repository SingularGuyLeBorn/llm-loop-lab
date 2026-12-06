"""600-item strict confirmation for GSM8K base vs soup2.

Reuses the 200-item strict holdout (indices 400-599) if present, then evaluates
indices 600-999 for both models with the official prompt/grading, and combines
the per-case outcomes into a paired 600-item comparison.

Target: project rule E.2 #19 (>=476/arm for 80% power).  Writes CONFIRM600 DONE.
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
LOG = os.path.join(LOGS, "confirm600.log")
STAGE34 = os.path.join(LOGS, "stage34.log")
EVAL = os.path.join(ROOT, "src", "llm_lab", "eval", "analysis", "eval_slice.py")
RES = os.path.join(ROOT, "runs", "eval_results")
BASE = os.path.join(ROOT, "models", "base", "Recurloop", "Recurloop-766M")
SOUP = os.path.join(ROOT, "models", "Recurloop-766M-soup2-0.25-0.25")
HOLD_START, HOLD_END = 400, 600
EXT_START, EXT_END = 600, 1000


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


def load_rows(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    return {r["idx"]: r["ok"] for r in json.load(open(path, encoding="utf-8"))["cases"]}


def main() -> None:
    log("waiting for STAGE34 DONE")
    while "STAGE34 DONE" not in read_log(STAGE34):
        time.sleep(30)

    log("stage34 done; building 600-item confirmation")
    rows = {}
    for tag, model in (("base", BASE), ("soup2", SOUP)):
        hold = os.path.join(RES, f"holdout_{tag}_{HOLD_START}_{HOLD_END}.json")
        prev = load_rows(hold)
        if len(prev) < HOLD_END - HOLD_START:
            out = hold
            run([PY, EVAL, "--model", model, "--task", "gsm8k",
                 "--start", str(HOLD_START), "--end", str(HOLD_END),
                 "--depth", "8", "--passes", "2", "--out", out])
            prev = load_rows(out)
        ext = os.path.join(RES, f"confirm600_{tag}_{EXT_START}_{EXT_END}.json")
        run([PY, EVAL, "--model", model, "--task", "gsm8k",
             "--start", str(EXT_START), "--end", str(EXT_END),
             "--depth", "8", "--passes", "2", "--out", ext])
        rows[tag] = {**prev, **load_rows(ext)}
        log(f"{tag}: {sum(rows[tag].values())}/{len(rows[tag])}")

    common = sorted(set(rows["base"]) & set(rows["soup2"]))
    b = sum(1 for i in common if not rows["base"][i] and rows["soup2"][i])
    c = sum(1 for i in common if rows["base"][i] and not rows["soup2"][i])
    nb = sum(rows["base"][i] for i in common)
    ns = sum(rows["soup2"][i] for i in common)
    log(f"PAIRED n={len(common)} base={nb} ({100*nb/len(common):.2f}%) "
        f"soup2={ns} ({100*ns/len(common):.2f}%) delta={100*(ns-nb)/len(common):+.2f}pp "
        f"b={b} c={c} mcnemar_p={mcnemar(b,c):.4f}")
    with open(os.path.join(RES, "confirm600_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"n": len(common), "base_correct": nb, "soup2_correct": ns,
                   "base_acc": round(100 * nb / len(common), 2),
                   "soup2_acc": round(100 * ns / len(common), 2),
                   "delta_pp": round(100 * (ns - nb) / len(common), 2),
                   "b_soup_only": b, "c_base_only": c,
                   "mcnemar_p": mcnemar(b, c)}, f, indent=2)
    log("CONFIRM600 DONE")


if __name__ == "__main__":
    main()
