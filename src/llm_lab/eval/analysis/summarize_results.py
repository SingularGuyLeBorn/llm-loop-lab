"""Summarise eval_results/*.json into one markdown table.

Handles both layouts:
  * public_eval:  {"model":..., "tasks": {"gsm8k": {"accuracy":.., "correct":.., "evaluated":..}}}
  * eval_slice / broad_eval: {"model":..., "task":..., "n":..., "correct":..., "accuracy":...}

Usage:
  python src/llm_lab/eval/analysis/summarize_results.py
  python src/llm_lab/eval/analysis/summarize_results.py --dir runs/eval_results --pattern "*.json"
  python src/llm_lab/eval/analysis/summarize_results.py --pair a.json b.json   # paired McNemar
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
import glob
import json
import math
import os
import re


def short_model(path: str) -> str:
    base = os.path.basename(str(path).rstrip("\\/"))
    return base or str(path)


def rows_from_file(path: str):
    d = json.load(open(path, encoding="utf-8"))
    model = short_model(d.get("model", "?"))
    out = []
    if "tasks" in d and isinstance(d["tasks"], dict):
        for task, rec in d["tasks"].items():
            out.append((task, model, rec.get("correct"), rec.get("evaluated"),
                        rec.get("accuracy")))
    elif "accuracy" in d:
        out.append((d.get("task", "?"), model, d.get("correct"),
                    d.get("n"), d.get("accuracy")))
    return out


def mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))


def paired(a_path: str, b_path: str) -> None:
    a = {r["idx"]: r["ok"] for r in json.load(open(a_path, encoding="utf-8"))["cases"]}
    b = {r["idx"]: r["ok"] for r in json.load(open(b_path, encoding="utf-8"))["cases"]}
    common = sorted(set(a) & set(b))
    b_only = sum(1 for i in common if b[i] and not a[i])
    a_only = sum(1 for i in common if a[i] and not b[i])
    na, nb = sum(a[i] for i in common), sum(b[i] for i in common)
    print(f"A={a_path}  {na}/{len(common)} = {100*na/len(common):.2f}%")
    print(f"B={b_path}  {nb}/{len(common)} = {100*nb/len(common):.2f}%")
    print(f"delta={100*(nb-na)/len(common):+.2f}pp  B-only={b_only}  A-only={a_only}")
    print(f"McNemar exact two-sided p={mcnemar(b_only, a_only):.4f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "runs" / "eval_results"))
    ap.add_argument("--pattern", default="*.json")
    ap.add_argument("--pair", nargs=2)
    a = ap.parse_args()

    if a.pair:
        paired(*a.pair)
        return

    table = []
    for path in sorted(glob.glob(os.path.join(a.dir, a.pattern))):
        try:
            table.extend(rows_from_file(path))
        except Exception as e:
            print(f"[skip] {os.path.basename(path)}: {e}")

    # Sort by task then model, and collapse duplicate task/model pairs (latest file wins).
    seen = {}
    for task, model, correct, n, acc in table:
        if acc is None:
            continue
        seen[(task, model)] = (correct, n, acc)

    print("| task | model | correct | n | acc |")
    print("|---|---|---|---|---|")
    for (task, model), (correct, n, acc) in sorted(seen.items()):
        print(f"| {task} | {model} | {correct} | {n} | {acc:.2f}% |")


if __name__ == "__main__":
    main()
