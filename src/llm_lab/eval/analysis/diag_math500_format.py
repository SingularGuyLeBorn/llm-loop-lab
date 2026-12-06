"""Diagnose MATH500 scoring: is a low score a reasoning failure or a format miss?

Generates completions with the *official* public_eval prompt / stops / budget
and then reports three things per case:

  judge_ok    official `_grade_gen` verdict (what public_eval counts)
  boxed       whether the completion contains a \\boxed{...}
  minerva     whether it contains "Final answer: The final answer is ..."
  loose_ok    a deliberately generous check: does the gold answer appear as the
              last number / in the last boxed / after "The answer is"?
  completion  the raw text (truncated in the console, full in JSONL)

If soup models have many `loose_ok=True, judge_ok=False` cases, the MATH500
regression is a format/scoring artifact, not a capability loss.

Usage (from E:\\llm-research, GPU free):
  python src/llm_lab/eval/analysis/diag_math500_format.py --model models/base/Recurloop/Recurloop-766M \
      --limit 20 --out runs/eval_results/diag_math500_base.jsonl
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
import re
import sys
import time

# ROOT is defined by the bootstrap block above
REPO = os.path.join(ROOT, "repos", "Recurloop")
sys.path.insert(0, REPO)

from evaluation.math_judge import (  # noqa: E402
    MathJudge, last_boxed_only_string, normalize_final_answer, remove_boxed,
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def loose_answers(completion: str):
    """Candidate answers a human would accept, most specific first."""
    out = []
    boxed = last_boxed_only_string(completion)
    if boxed is not None:
        try:
            out.append(remove_boxed(boxed))
        except AssertionError:
            pass
    m = re.findall(r"answer is\s*\$?([^\n.$]+)", completion, flags=re.I)
    if m:
        out.append(m[-1])
    m = re.findall(r"final answer[:\s]*\$?([^\n.$]+)", completion, flags=re.I)
    if m:
        out.append(m[-1])
    nums = re.findall(r"-?\d+(?:\.\d+)?", completion)
    if nums:
        out.append(nums[-1])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--max_new_tokens", type=int, default=0,
                    help="debug override; 0 keeps the official budget")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    # public_eval imports load_dataset lazily; HF_HUB_OFFLINE is set by caller.
    from evaluation import public_eval as pe
    from recurloop.reference import ParallelKV
    from recurloop.runtime import load_model

    model, tokenizer, meta = load_model(a.model, None)
    engine = ParallelKV(model, passes=a.passes, depth=a.depth)
    log(f"model={a.model} sha={meta['model_sha256'][:12]} depth={a.depth} passes={a.passes}")

    cases = pe._load_cases("math500")[: a.limit]
    judge = MathJudge()
    rows = []
    n_judge = n_loose = n_boxed = 0
    t0 = time.time()
    for idx, case in enumerate(cases):
        ids = [0] + tokenizer.encode(case["prompt"], add_special_tokens=False).ids
        budget = min(case["max_new_tokens"],
                     model.config.max_position_embeddings - len(ids))
        if a.max_new_tokens:
            budget = min(budget, a.max_new_tokens)
        res = pe.complete(engine, tokenizer, ids, budget, 1234 + idx, case["stops"])
        completion = res["completion"]
        judge_ok = bool(pe._grade_gen(case, completion))
        loose = loose_answers(completion)
        gold = normalize_final_answer(str(case["gold"]))
        loose_ok = any(normalize_final_answer(x) == gold for x in loose)
        boxed = last_boxed_only_string(completion) is not None
        n_judge += int(judge_ok)
        n_loose += int(loose_ok)
        n_boxed += int(boxed)
        rows.append({
            "id": case["id"], "gold": case["gold"], "judge_ok": judge_ok,
            "loose_ok": loose_ok, "boxed": boxed,
            "loose_candidates": loose[:4], "completion": completion,
        })
        log(f"{idx+1}/{len(cases)} id={case['id']} gold={case['gold']} "
            f"judge={judge_ok} loose={loose_ok} boxed={boxed} "
            f"len={len(completion)}")
        if (idx + 1) % 5 == 0:
            log(f"  running judge={n_judge} loose={n_loose} boxed={n_boxed}")

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    log(f"SUMMARY n={len(rows)} judge={n_judge} loose={n_loose} boxed={n_boxed} "
        f"seconds={time.time()-t0:.1f}")
    log(f"saved {a.out}")


if __name__ == "__main__":
    main()
