"""Summarize the passes-jitter experiment (GSM8K-100, depth 8).

Reads `runs/eval_results/pjit_{arm}_p{p}.json` and prints the 2x3 table
plus the pre-registered success criteria from `runs/legacy_2026-12-05/midtrain/loop_pjit/README.md`.

Usage:
  python src/llm_lab/eval/analysis/analyze_pjit.py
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
ARMS = ("ctrl_p2", "pjit")
PASSES = (2, 1, 3)


def acc(arm: str, p: int):
    path = os.path.join(RES, f"pjit_{arm}_p{p}.json")
    if not os.path.exists(path):
        return None
    d = json.load(open(path, encoding="utf-8"))
    return d["tasks"]["gsm8k"]["accuracy"]


def main() -> None:
    table = {}
    print("| arm | p=2 | p=1 | p=3 |")
    print("|---|---|---|---|")
    for arm in ARMS:
        row = []
        for p in PASSES:
            v = acc(arm, p)
            table[(arm, p)] = v
            row.append("—" if v is None else f"{v:.0f}%")
        print(f"| {arm} | " + " | ".join(row) + " |")

    c1, j1 = table[("ctrl_p2", 1)], table[("pjit", 1)]
    c2, j2 = table[("ctrl_p2", 2)], table[("pjit", 2)]
    if None not in (c1, j1, c2, j2):
        gain = j1 - c1
        loss = j2 - c2
        print(f"\np=1 gain {gain:+.1f}pp; p=2 change {loss:+.1f}pp")
        if gain >= 25 and loss >= -5:
            print("verdict: SUCCESS (p=1 restored, p=2 retained)")
        elif gain >= 15 and loss >= -8:
            print("verdict: PARTIAL (efficiency/accuracy trade-off)")
        elif gain < 10 or loss < -8:
            print("verdict: FAIL")
        else:
            print("verdict: inconclusive")
    else:
        print("\n(incomplete: some cells missing)")


if __name__ == "__main__":
    main()
