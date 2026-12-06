"""Evaluate a contiguous slice of the official public_eval cases.

`public_eval --limit N --shard k/n` first truncates to the first N cases and
*then* shards by index, so it cannot express "items 200-399".  This script
loads the same official cases, slices [start, end), and reuses the official
`complete` / `_grade_gen` functions, so prompts, stops, budgets and grading are
identical.  It also stores per-case outcomes, enabling paired McNemar tests.

Usage (from the project root, GPU serial):
  python -m llm_lab.eval.analysis.eval_slice --model Recurloop-766M \
      --task gsm8k --start 200 --end 400 --depth 8 --passes 2 \
      --out runs/eval_results/slice_gsm8k_base_200_400.json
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
import sys
import time

# ROOT is defined by the bootstrap block above
REPO = os.path.join(ROOT, "repos", "Recurloop")
sys.path.insert(0, REPO)

import torch  # noqa: E402


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", default="gsm8k")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=0, help="0 = to the end")
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from evaluation import public_eval as pe
    from recurloop.reference import ParallelKV
    from recurloop.runtime import load_model

    model, tokenizer, meta = load_model(a.model, None)
    engine = ParallelKV(model, passes=a.passes, depth=a.depth)
    cases = pe._load_cases(a.task)
    end = len(cases) if a.end <= 0 else min(a.end, len(cases))
    start = max(0, min(a.start, end))
    log(f"model={a.model} sha={meta['model_sha256'][:12]} task={a.task} "
        f"slice=[{start},{end}) depth={a.depth} passes={a.passes}")

    rows = []
    correct = 0
    t0 = time.time()
    with torch.inference_mode():
        for idx in range(start, end):
            case = cases[idx]
            if case["mode"] != "gen":
                raise ValueError(f"slice eval only supports generation tasks, got {case['mode']}")
            ids = [0] + tokenizer.encode(case["prompt"], add_special_tokens=False).ids
            budget = min(case["max_new_tokens"],
                         model.config.max_position_embeddings - len(ids))
            if budget < 1:
                ids = [0] + ids[-(model.config.max_position_embeddings - 65):]
                budget = 64
            res = pe.complete(engine, tokenizer, ids, budget, 1234 + idx, case["stops"])
            completion = res["completion"]
            ok = bool(pe._grade_gen(case, completion))
            correct += int(ok)
            rows.append({"idx": idx, "id": case["id"], "gold": case["gold"],
                         "ok": ok, "completion": completion})
            done = idx - start + 1
            if done % 25 == 0:
                log(f"  {done}/{end-start} acc={100.0*correct/done:.2f}% "
                    f"({correct}/{done}) [{time.time()-t0:.0f}s]")

    n = end - start
    summary = {
        "model": a.model, "model_sha256": meta["model_sha256"],
        "task": a.task, "start": start, "end": end, "n": n,
        "depth": a.depth, "passes": a.passes,
        "correct": correct, "accuracy": round(100.0 * correct / max(1, n), 2),
        "seconds": round(time.time() - t0, 1),
        "cases": rows,
    }
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False)
    log(f"RESULT {correct}/{n} = {summary['accuracy']:.2f}%  saved {a.out}")


if __name__ == "__main__":
    main()
