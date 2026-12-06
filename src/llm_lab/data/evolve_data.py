"""Stage-adaptive data synthesis.

Evaluates the CURRENT student on held-out synthetic items grouped by family,
then re-weights template sampling toward weak families and emits a new batch.
Nothing here reads benchmark questions: the feedback signal is the model's own
accuracy on original template families, so the data evolves with training stage.
"""
import argparse
import json
import os
import random
import re
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from generate_data import gen_family, OUT, BASE  # noqa: E402

NUM = re.compile(r"-?\d+")


def last_num(s):
    n = NUM.findall(s.replace(",", ""))
    return n[-1] if n else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=999)
    ap.add_argument("--per-template", type=int, default=20)
    ap.add_argument("--extra", type=int, default=60,
                    help="extra rows to generate for the weakest families")
    ap.add_argument("--output", default=os.path.join(OUT, "stage2.jsonl"))
    a = ap.parse_args()

    rng = random.Random(a.seed)
    allrows = []
    files = [("templates_math_gsm.json", "math"),
             ("templates_math_symbolic.json", "math"),
             ("templates_code.json", "code")]
    if os.path.exists(os.path.join(BASE, "templates_stage2.json")):
        files.append(("templates_stage2.json", "rl"))
    for fn, kind in files:
        ts = json.load(open(os.path.join(BASE, fn), encoding="utf-8"))
        for t in ts:
            allrows.extend(gen_family(t, a.per_template, rng, kind))
    print(f"[evolve] held-out synthetic rows: {len(allrows)}", flush=True)

    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        a.model, trust_remote_code=True, torch_dtype=torch.bfloat16,
    ).cuda().eval()
    if not hasattr(model.config, "num_hidden_layers"):
        model.config.num_hidden_layers = getattr(model.config, "core_depth", 8)

    per = {}
    for r in allrows:
        fam = r["family"]
        prompt = "Question: " + r["question"] + "\nAnswer:"
        enc = tok(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=64, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        text = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        ok = r["gold"] and last_num(text) == last_num(r["gold"])
        d = per.setdefault(fam, [0, 0])
        d[0] += int(ok)
        d[1] += 1
    scores = {k: round(v[0] / max(v[1], 1), 4) for k, v in per.items()}
    sp = os.path.join(OUT, "family_scores.json")
    with open(sp, "w", encoding="utf-8") as f:
        json.dump(scores, f, indent=2)
    print(f"[evolve] family scores -> {sp}", flush=True)

    # Weakest families get the most new samples; never zero out strong ones.
    ranked = sorted(scores, key=lambda k: scores[k])
    extra_rows = []
    for i, fam in enumerate(ranked):
        n = a.extra if i < 5 else max(8, a.extra // 4)
        for fn, kind in files:
            for t in json.load(open(os.path.join(BASE, fn), encoding="utf-8")):
                if t["family"] == fam:
                    extra_rows.extend(gen_family(t, n, rng, kind))
    with open(a.output, "w", encoding="utf-8") as f:
        for r in extra_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[evolve] emitted {len(extra_rows)} new rows -> {a.output}", flush=True)
    print("[evolve] weakest:", [(k, scores[k]) for k in ranked[:8]], flush=True)
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
