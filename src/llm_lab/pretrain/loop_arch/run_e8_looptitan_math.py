"""E8: Evaluate LoopTitan released Looped (6x2) vs Unrolled (12x1) on math tasks
(GSM8K & MATH500) + wikitext-2 held-out CE, testing Saunshi et al. (ICLR 2025):
BPB/PPL ties while mathematical reasoning may favor parameter-shared looping.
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
import math
import os
import re
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import PreTrainedTokenizerFast

# ROOT is defined by the bootstrap block above
sys.path.insert(0, str(ROOT / "src" / "llm_lab" / "pretrain" / "looptitan"))
sys.path.insert(0, str(ROOT / "repos" / "Recurloop"))

from eval_release import build_model, load_text, evaluate as eval_ce  # noqa: E402
from evaluation.math_judge import (  # noqa: E402
    last_boxed_only_string, normalize_final_answer, remove_boxed,
)

GSM_Q = ROOT / "data" / "benches" / "gsm8k.jsonl"
GSM_G = ROOT / "data" / "benches" / "gsm8k_gold.jsonl"
MATH_Q = ROOT / "data" / "benches" / "math500.jsonl"
WIKI = ROOT / "data" / "benches" / "wikitext-2-test.parquet"

FEW_SHOT_GSM = (
    "Question: There are 15 trees in the grove. Grove workers will plant trees in the grove today. "
    "After they are done, there will be 21 trees. How many trees did the grove workers plant today?\n"
    "Answer: There are 15 trees originally. Then there were 21 trees after some more were planted. "
    "So there must have been 21 - 15 = 6. The answer is 6.\n\n"
    "Question: If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?\n"
    "Answer: There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5. The answer is 5.\n\n"
    "Question: Shawn has five toys. For Christmas, he got two toys each from his mom and dad. "
    "How many toys does he have now?\n"
    "Answer: Shawn started with 5 toys. If he got 2 toys each from his mom and dad, then that is 4 more toys. "
    "5 + 4 = 9. The answer is 9.\n\n"
    "Question: Olivia has $23. She bought five bagels for $3 each. How much money does she have left?\n"
    "Answer: Olivia had 23 dollars. 5 bagels for 3 dollars each will be 5 x 3 = 15 dollars. "
    "So she has 23 - 15 = 8 dollars left. The answer is 8.\n\n"
)


def num_ans(s: str) -> str:
    s = str(s).replace(",", "")
    m = re.findall(r"-?\d+(?:\.\d+)?", s)
    if not m:
        return ""
    v = m[-1]
    return v.rstrip("0").rstrip(".") if "." in v else v


def load_tok(model_dir: Path) -> PreTrainedTokenizerFast:
    tok_path = model_dir / "tokenizer.json"
    if not tok_path.exists():
        tok_path = ROOT / "models" / "base" / "NaturalScale" / "LoopTitan" / "LoopTitan-MoE12-Revisit-1.3B-A0.3B-Muon" / "tokenizer.json"
    tok = PreTrainedTokenizerFast(tokenizer_file=str(tok_path))
    if tok.eos_token_id is None:
        tok.eos_token_id = 0
    return tok


@torch.inference_mode()
def greedy_gen(model, tok, prompt: str, max_new: int, stops: tuple[str, ...], num_visits: int | None) -> str:
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
    if ids.shape[1] > 1536:
        ids = ids[:, -1536:]
    cur = ids
    out_ids = []
    for _ in range(max_new):
        kwargs = {"num_visits": num_visits} if num_visits is not None else {}
        logits = model(cur, **kwargs).logits[:, -1, :]
        nxt = logits.argmax(dim=-1, keepdim=True)
        tid = int(nxt.item())
        if tid == tok.eos_token_id:
            break
        out_ids.append(tid)
        cur = torch.cat([cur, nxt], dim=1)
        if len(out_ids) % 8 == 0:
            so_far = tok.decode(out_ids, skip_special_tokens=True)
            if any(st in so_far for st in stops):
                break
    txt = tok.decode(out_ids, skip_special_tokens=True)
    for st in stops:
        if st in txt:
            txt = txt.split(st)[0]
    return txt


def eval_model(tag: str, model_dir: Path, gsm_n: int, math_n: int, wiki_tokens: int, num_visits: int | None) -> dict:
    tok = load_tok(model_dir)
    torch.cuda.reset_peak_memory_stats()
    cfg, model = build_model(model_dir, "cuda", torch.bfloat16)

    wiki_text = load_text(WIKI, limit_chars=200_000)
    wiki = eval_ce(model, tok, wiki_text, seq_len=1024, max_tokens=wiki_tokens,
                   device="cuda", num_visits=num_visits)
    wiki["ppl"] = round(math.exp(min(wiki["ce"], 20.0)), 3)

    # GSM8K 4-shot
    qs = [json.loads(l) for l in open(GSM_Q, encoding="utf-8") if l.strip()][:gsm_n]
    golds = {str(r["id"]): r["gold"] for r in (json.loads(l) for l in open(GSM_G, encoding="utf-8") if l.strip())}
    g_ok, g_cases = 0, []
    t0 = time.time()
    for i, r in enumerate(qs):
        comp = greedy_gen(model, tok, FEW_SHOT_GSM + f"Question: {r['question']}\nAnswer:",
                          max_new=128, stops=("\nQuestion:", "\n\n"), num_visits=num_visits)
        gold = num_ans(str(golds.get(str(r["id"]), "")).split("####")[-1])
        ok = bool(gold and num_ans(comp) == gold)
        g_ok += int(ok)
        g_cases.append({"idx": i, "ok": ok, "pred": num_ans(comp), "gold": gold})
        if (i + 1) % 25 == 0:
            print(f"  [E8 {tag} gsm8k] {i+1}/{gsm_n} = {g_ok}/{i+1} ({100*g_ok/(i+1):.1f}%)", flush=True)
    g_sec = round(time.time() - t0, 1)

    # MATH500 loaded from local HF datasets cache (data/benches/math500.jsonl omits gold answers)
    from datasets import load_dataset
    ds_m = load_dataset("HuggingFaceH4/MATH-500", split="test")
    m_rows = [ds_m[i] for i in range(min(math_n, len(ds_m)))]
    m_ok, m_cases = 0, []
    t1 = time.time()
    for i, r in enumerate(m_rows):
        q = r.get("problem") or r.get("question", "")
        g_raw = str(r.get("answer") or r.get("gold", ""))
        assert g_raw, f"MATH500 row {i} missing gold answer"
        comp = greedy_gen(model, tok, f"Problem:\n{q}\n\nSolution:",
                          max_new=160, stops=("\nProblem:", "\n\nProblem"), num_visits=num_visits)
        bx = last_boxed_only_string(comp)
        pred_raw = remove_boxed(bx) if bx else num_ans(comp)
        ok = bool(g_raw and normalize_final_answer(pred_raw) == normalize_final_answer(g_raw))
        m_ok += int(ok)
        m_cases.append({"idx": i, "ok": ok, "pred": pred_raw[:64], "gold": g_raw[:64]})
    m_sec = round(time.time() - t1, 1)
    peak_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    del model
    torch.cuda.empty_cache()

    res = {
        "tag": tag, "model_dir": str(model_dir), "num_visits": num_visits,
        "wiki": wiki,
        "gsm8k": {"correct": g_ok, "n": len(qs), "accuracy": round(100 * g_ok / max(1, len(qs)), 2),
                  "seconds": g_sec, "cases": g_cases},
        "math500": {"correct": m_ok, "n": len(m_rows), "accuracy": round(100 * m_ok / max(1, len(m_rows)), 2),
                    "seconds": m_sec, "cases": m_cases},
        "peak_vram_mb": peak_mb,
    }
    print(f"[E8 {tag}] wiki_ce={wiki['ce']:.4f} ppl={wiki['ppl']} "
          f"gsm8k={g_ok}/{len(qs)} ({res['gsm8k']['accuracy']}%) "
          f"math500={m_ok}/{len(m_rows)} ({res['math500']['accuracy']}%) "
          f"vram={peak_mb}MB", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gsm-limit", type=int, default=100)
    ap.add_argument("--math-limit", type=int, default=50)
    ap.add_argument("--wiki-tokens", type=int, default=16384)
    ap.add_argument("--out", default=str(ROOT / "runs" / "eval_results" / "e8_looptitan_math.json"))
    a = ap.parse_args()

    pairs = [
        ("looped_6x2_v2", ROOT / "models" / "base" / "NaturalScale" / "LoopTitan" / "LoopTitan-Looped-1.3B-A0.2B-Muon", 2),
        ("unrolled_12x1_v1", ROOT / "models" / "base" / "NaturalScale" / "LoopTitan" / "LoopTitan-Unrolled-1.3B-A0.2B-Muon", 1),
        ("looped_6x2_v3", ROOT / "models" / "base" / "NaturalScale" / "LoopTitan" / "LoopTitan-Looped-1.3B-A0.2B-Muon", 3),
    ]
    out = {"experiment": "E8_looptitan_math", "models": {}}
    for tag, d, nv in pairs:
        if not (d / "model.safetensors").exists():
            print(f"[E8] skip {tag}: missing {d / 'model.safetensors'}", flush=True)
            continue
        out["models"][tag] = eval_model(tag, d, a.gsm_limit, a.math_limit, a.wiki_tokens, nv)

    # Paired McNemar on GSM8K Looped(v2) vs Unrolled(v1)
    if "looped_6x2_v2" in out["models"] and "unrolled_12x1_v1" in out["models"]:
        lc = {c["idx"]: c["ok"] for c in out["models"]["looped_6x2_v2"]["gsm8k"]["cases"]}
        uc = {c["idx"]: c["ok"] for c in out["models"]["unrolled_12x1_v1"]["gsm8k"]["cases"]}
        b = sum(1 for i in lc if lc[i] and not uc.get(i, False))
        c = sum(1 for i in lc if not lc[i] and uc.get(i, False))
        n = b + c
        p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / (2 ** n))
        out["paired_gsm8k_looped_vs_unrolled"] = {"looped_only": b, "unrolled_only": c, "mcnemar_p": round(p, 4)}
        print(f"[E8 paired] looped_only={b} unrolled_only={c} p={p:.4f}", flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"[E8] saved -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
