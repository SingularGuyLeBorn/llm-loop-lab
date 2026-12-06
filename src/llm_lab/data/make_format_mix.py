"""Build format-mixed SFT data from the stage-3 CoT set.

Motivation: the stage-3 data always ends with "The answer is X." (GSM8K style).
MATH500's official 4-shot prompt is Minerva style and the judge only accepts a
`\\boxed{}` or the exact "Final Answer: The final answer is ..." phrase.  A model
fine-tuned on one fixed ending therefore looks much worse on MATH500 even when
the reasoning is intact.

This script emits the same CoT under two prompt/answer formats, 50/50:

  gsm8k:   Question: ...\n<CoT>\nThe answer is X.
  minerva: Problem:\n...\n\nSolution: <CoT>\nFinal Answer: The final answer is
           \\boxed{X}. I hope it is correct.

Training on both should teach the model to follow the format demonstrated in
context instead of collapsing to one ending.

Usage:
  python make_format_mix.py \
    --input generated/gen_stage3_cot.jsonl \
    --out generated/gen_stage3_cot_formatmix.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import re


def split_row(row: dict) -> tuple[str, str, str]:
    q = row["question"]
    text = row["text"]
    head = "Question: " + q
    if not text.startswith(head):
        raise ValueError(f"row does not start with question: {text[:80]!r}")
    body = text[len(head):].lstrip("\n")
    m = list(re.finditer(r"\n?The answer is\s+", body))
    if not m:
        raise ValueError(f"no answer sentence: {body[-120:]!r}")
    cut = m[-1].start()
    body = body[:cut].rstrip()
    if not body.endswith((".", "!", "?")):
        body += "."
    return q, body, str(row["answer"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--minerva_frac", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=20261205)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.input, encoding="utf-8") if l.strip()]
    parsed = []
    for i, row in enumerate(rows):
        try:
            q, body, ans = split_row(row)
        except ValueError as e:
            print(f"[skip] {i}: {e}")
            continue
        parsed.append((row, q, body, ans))

    # Assign formats by a seeded shuffle of row positions, not by row order.
    # Alternating (i % 2) silently confounds format with source whenever the
    # input itself alternates between two generators (stage3/stage4 mix).
    n_min = int(round(len(parsed) * a.minerva_frac))
    order = list(range(len(parsed)))
    random.Random(a.seed).shuffle(order)
    minerva_idx = set(order[:n_min])

    out = []
    n_out_min = 0
    for i, (row, q, body, ans) in enumerate(parsed):
        use_minerva = i in minerva_idx
        if use_minerva:
            text = (f"Problem:\n{q}\n\nSolution: {body}\n"
                    f"Final Answer: The final answer is \\boxed{{{ans}}}. "
                    f"I hope it is correct.")
            fmt = "minerva"
            n_out_min += 1
        else:
            text = f"Question: {q}\n{body}\nThe answer is {ans}."
            fmt = "gsm8k"
        rec = dict(row)
        rec["text"] = text
        rec["format"] = fmt
        out.append(rec)

    with open(a.out, "w", encoding="utf-8") as f:
        for rec in out:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[formatmix] wrote {len(out)} rows to {a.out} "
          f"(minerva={n_out_min}, gsm8k={len(out)-n_out_min})")


if __name__ == "__main__":
    main()
