"""Compare the passes sweep (GSM8K-100, depth 8).

Reads `runs/eval_results/passes{p}_{model}.json` written by
`scripts/eval/passes_sweep.ps1` and prints accuracy plus deltas relative to passes=2
(the in-distribution setting), using the known passes=2 numbers from RESULTS.md
when the JSON is absent.

Usage:
  python src/llm_lab/eval/analysis/analyze_passes.py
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

RES = str(ROOT / "runs" / "eval_results")
P2 = {"base": 52.0, "soup2": 62.0}


def load(tag: str):
    path = os.path.join(RES, f"passes{tag}.json")
    if not os.path.exists(path) and tag == "1_base":
        # diag_math500.ps1 reruns base p=1 on the first 50 cases only
        path = os.path.join(RES, "passes1_base50.json")
    if not os.path.exists(path):
        return None
    d = json.load(open(path, encoding="utf-8"))
    if "tasks" in d:
        rec = next(iter(d["tasks"].values()))
        return rec.get("accuracy")
    return d.get("accuracy")


def main() -> None:
    print("| model | passes=1 | passes=2 (ref) | passes=3 |")
    print("|---|---|---|---|")
    for model in ("base", "soup2"):
        p1 = load(f"1_{model}")
        p3 = load(f"3_{model}")
        p2 = load(f"2_{model}")
        if p2 is None:
            p2 = P2[model]
        fmt = lambda x: "—" if x is None else f"{x:.1f}%"
        c1 = fmt(p1)
        if model == "base" and p1 is not None and not os.path.exists(
                os.path.join(RES, "passes1_base.json")):
            c1 += " (n=50)"
        print(f"| {model} | {c1} | {fmt(p2)} | {fmt(p3)} |")
    print()
    print("deltas vs passes=2 (pp):")
    for model in ("base", "soup2"):
        p2 = load(f"2_{model}") or P2[model]
        for p in (1, 3):
            v = load(f"{p}_{model}")
            if v is not None:
                print(f"  {model} p={p}: {v - p2:+.1f}pp")


if __name__ == "__main__":
    main()
