"""Broad multiple-choice evaluation for Recurloop checkpoints.

Scores the *official* public_eval cases (same prompts, same acc/acc_norm rules)
in-process with the reference ParallelKV engine, so base and soup checkpoints
are compared on identical items.  Stores per-case outcomes so the comparison
can be paired (McNemar), which is far more sensitive than comparing two
independent accuracies.

The official `public_eval` CLI cannot be used offline here because its dataset
builder cache is absent; `bench_shim` maps the same official parquet files.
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
import random
import sys
import time

import torch

# ROOT is defined by the bootstrap block above
REPO = os.path.join(ROOT, "repos", "Recurloop")
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(ROOT, "src", "llm_lab", "pretrain", "training_free_loop"))

TASKS = ("arc_challenge", "hellaswag", "openbookqa", "winogrande")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--limit", type=int, default=600, help="cases per task")
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--passes", type=int, default=2)
    a = ap.parse_args()

    import bench_shim

    pe = bench_shim.install()
    from recurloop.reference import ParallelKV
    from recurloop.runtime import load_model

    model, tokenizer, meta = load_model(a.model, None)
    engine = ParallelKV(model, passes=a.passes, depth=a.depth)
    log(f"model={a.model} sha={meta['model_sha256'][:12]} depth={a.depth} passes={a.passes}")

    tasks = [t.strip() for t in a.tasks.split(",") if t.strip()]
    results = {"model": a.model, "model_sha256": meta["model_sha256"],
               "depth": a.depth, "passes": a.passes, "limit": a.limit,
               "tasks": {}}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)

    with torch.inference_mode():
        for task in tasks:
            cases = pe._load_cases(task)
            if a.limit and len(cases) > a.limit:
                idx = sorted(random.Random(1234).sample(range(len(cases)), a.limit))
                cases = [cases[i] for i in idx]
            correct = 0
            outcomes = []
            t0 = time.time()
            for i, case in enumerate(cases):
                pred, _ = pe._score_mc_pairs(engine, tokenizer, case["pairs"],
                                             case["metric"], 1234 + i)
                ok = int(pred == case["gold"])
                correct += ok
                outcomes.append({"id": case["id"], "ok": ok, "pred": pred, "gold": case["gold"]})
                if (i + 1) % 100 == 0:
                    log(f"  {task} {i+1}/{len(cases)} acc={100*correct/(i+1):.2f}%")
            acc = 100.0 * correct / max(1, len(cases))
            results["tasks"][task] = {"accuracy": round(acc, 2), "correct": correct,
                                      "n": len(cases), "seconds": round(time.time() - t0, 1),
                                      "outcomes": outcomes}
            log(f"{task:14s} acc={acc:.2f}% ({correct}/{len(cases)}) [{time.time()-t0:.0f}s]")
            with open(a.out, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=1)

    log(f"saved {a.out}")


if __name__ == "__main__":
    main()
