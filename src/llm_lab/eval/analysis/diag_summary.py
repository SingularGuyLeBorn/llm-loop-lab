"""Summarise the MATH500 format diagnostic.

Reads the JSONL files written by `diag_math500_format.py` and prints, per model:

  * judge_ok x loose_ok contingency table
  * boxed-rate
  * how many judge failures are loose-correct (format artifact candidates)
  * a few example completions for judge=0 / loose=1

Usage:
  python src/llm_lab/eval/analysis/diag_summary.py \
    --base runs/eval_results/diag_math500_base.jsonl \
    --soup2 runs/eval_results/diag_math500_soup2.jsonl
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
import json
import os


def load(path: str):
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def summarize(tag: str, rows) -> dict:
    if not rows:
        print(f"[{tag}] missing/empty")
        return {}
    n = len(rows)
    j = sum(r["judge_ok"] for r in rows)
    lo = sum(r["loose_ok"] for r in rows)
    bx = sum(r["boxed"] for r in rows)
    jl = sum(r["judge_ok"] and r["loose_ok"] for r in rows)
    j_only = sum(r["judge_ok"] and not r["loose_ok"] for r in rows)
    l_only = sum(r["loose_ok"] and not r["judge_ok"] for r in rows)
    neither = sum(not r["judge_ok"] and not r["loose_ok"] for r in rows)
    print(f"\n[{tag}] n={n}  judge={j} ({100*j/n:.1f}%)  "
          f"loose={lo} ({100*lo/n:.1f}%)  boxed={bx} ({100*bx/n:.1f}%)")
    print(f"  judge & loose   : {jl}")
    print(f"  judge only      : {j_only}")
    print(f"  loose only      : {l_only}   <-- judge-miss / reasoning-ok")
    print(f"  neither         : {neither}")
    ex = [r for r in rows if r["loose_ok"] and not r["judge_ok"]]
    for r in ex[:3]:
        tail = r["completion"].strip().replace("\n", " | ")[-260:]
        print(f"  EX id={r['id']} gold={r['gold']} boxed={r['boxed']} "
              f"cands={r['loose_candidates']}\n    ...{tail}")
    return {"n": n, "judge": j, "loose": lo, "boxed": bx, "loose_only": l_only}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(ROOT / "runs" / "eval_results" / "diag_math500_base.jsonl"))
    ap.add_argument("--soup2", default=str(ROOT / "runs" / "eval_results" / "diag_math500_soup2.jsonl"))
    ap.add_argument("--format", dest="format_path",
                    default=str(ROOT / "runs" / "eval_results" / "diag_math500_formatmix.jsonl"))
    a = ap.parse_args()

    summary = {}
    for tag, path in (("base", a.base), ("soup2", a.soup2),
                      ("formatmix", a.format_path)):
        summary[tag] = summarize(tag, load(path))

    if summary.get("base"):
        b = summary["base"]
        for tag in ("soup2", "formatmix"):
            s = summary.get(tag)
            if s:
                print(f"\n[delta {tag} - base] judge {s['judge'] - b['judge']:+d}, "
                      f"loose {s['loose'] - b['loose']:+d}, "
                      f"boxed {s['boxed'] - b['boxed']:+d} (n={b['n']} each)")


if __name__ == "__main__":
    main()
