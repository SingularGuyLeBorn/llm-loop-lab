"""E0: Zero-training inference-time depth recycling (negative control).

Repeats the middle transformer layers [mid_start, mid_end) R times at inference
without any weight updates, measuring wikitext-2 PPL, GSM8K-50 accuracy, TPS,
peak VRAM, and layer-output cosine similarity across repeats.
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
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

# ROOT is defined by the bootstrap block above
WIKI = ROOT / "data" / "benches" / "wikitext-2-test.parquet"
GSM_Q = ROOT / "data" / "benches" / "gsm8k.jsonl"
GSM_G = ROOT / "data" / "benches" / "gsm8k_gold.jsonl"


def numeric_answer(s: str) -> str:
    s = str(s).replace(",", "")
    m = re.findall(r"-?\d+(?:\.\d+)?", s)
    if not m:
        return ""
    val = m[-1]
    if "." in val:
        val = val.rstrip("0").rstrip(".")
    return val


def load_wiki_text(max_chars: int = 80_000) -> str:
    import pyarrow.parquet as pq
    tbl = pq.read_table(WIKI)
    text = "\n".join(str(x) for x in tbl.column("text").to_pylist() if str(x).strip())
    return text[:max_chars]


def build_recycled_layers(orig_layers, start: int, end: int, repeats: int) -> torch.nn.ModuleList:
    """Plain ModuleList of shared layer refs so PyTorch slicing returns ModuleList cleanly."""
    orig = list(orig_layers)
    return torch.nn.ModuleList(orig[:start] + orig[start:end] * repeats + orig[end:])


@torch.inference_mode()
def eval_ppl(model, tok, text: str, seq_len: int = 512, max_tokens: int = 8192) -> dict:
    ids = tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
    ids = ids[:max_tokens]
    nll_sum, tok_cnt = 0.0, 0
    for i in range(0, len(ids) - 1, seq_len):
        chunk = ids[i:i + seq_len + 1].unsqueeze(0).to(model.device)
        if chunk.shape[1] < 2:
            continue
        out = model(input_ids=chunk[:, :-1], use_cache=False)
        logits = out.logits.float()
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                               chunk[:, 1:].reshape(-1), reduction="sum")
        nll_sum += float(loss)
        tok_cnt += chunk.shape[1] - 1
    ce = nll_sum / max(1, tok_cnt)
    return {"ce": round(ce, 4), "ppl": round(math.exp(min(ce, 20.0)), 2), "tokens": tok_cnt}


@torch.inference_mode()
def eval_repeat_cosine(model, tok, start: int, end: int, repeats: int) -> list[float]:
    if repeats < 2:
        return []
    prompt = "Question: A store sells 12 apples per box. If Maya buys 4 boxes and gives away 9 apples, how many remain?\nAnswer:"
    ids = tok(prompt, return_tensors="pt")["input_ids"].to(model.device)
    captured = []
    target_layer = model.model.layers[end - 1]

    def hook(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        captured.append(h.detach().float().cpu())

    hnd = target_layer.register_forward_hook(hook)
    try:
        model(input_ids=ids, use_cache=False)
    finally:
        hnd.remove()
    cos_list = []
    for a, b in zip(captured[:-1], captured[1:]):
        c = F.cosine_similarity(a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1]), dim=-1).mean()
        cos_list.append(round(float(c), 5))
    return cos_list


@torch.inference_mode()
def eval_gsm8k(model, tok, limit: int = 50, max_new: int = 192) -> dict:
    qs = [json.loads(l) for l in open(GSM_Q, encoding="utf-8") if l.strip()][:limit]
    golds = {str(r["id"]): r["gold"] for r in (json.loads(l) for l in open(GSM_G, encoding="utf-8") if l.strip())}
    correct, gen_tokens = 0, 0
    t0 = time.time()
    for r in qs:
        prompt = f"Question: {r['question']}\nSolve step by step and end with 'The answer is X.'.\nAnswer:"
        ids = tok(prompt, return_tensors="pt")["input_ids"].to(model.device)
        # Note: use_cache=False because repeated layers share layer_idx keys in DynamicCache
        out = model.generate(
            ids, max_new_tokens=max_new, do_sample=False, use_cache=False,
            pad_token_id=tok.pad_token_id,
        )
        new_ids = out[0][ids.shape[1]:]
        gen_tokens += int(new_ids.shape[0])
        txt = tok.decode(new_ids, skip_special_tokens=True)
        gold = numeric_answer(str(golds.get(str(r["id"]), "")).split("####")[-1])
        correct += int(numeric_answer(txt) == gold and gold != "")
    dt = max(1e-3, time.time() - t0)
    return {
        "correct": correct, "n": len(qs),
        "accuracy": round(100.0 * correct / max(1, len(qs)), 2),
        "gen_tokens": gen_tokens, "seconds": round(dt, 1),
        "tps_nocache": round(gen_tokens / dt, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--mid-start", type=int, default=6)
    ap.add_argument("--mid-end", type=int, default=18)
    ap.add_argument("--repeats", default="1,2,3")
    ap.add_argument("--gsm-limit", type=int, default=50)
    ap.add_argument("--wiki-tokens", type=int, default=8192)
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=a.trust_remote_code)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16, trust_remote_code=a.trust_remote_code
    ).cuda().eval()

    orig_layers = model.model.layers
    n_layers = len(orig_layers)
    wiki_text = load_wiki_text()
    reps = [int(x) for x in a.repeats.split(",") if x.strip()]

    results = {
        "experiment": "E0_depth_recycle",
        "tag": a.tag, "model": a.model, "n_layers": n_layers,
        "mid_start": a.mid_start, "mid_end": a.mid_end,
        "runs": {},
    }
    for r in reps:
        torch.cuda.reset_peak_memory_stats()
        if r == 1:
            model.model.layers = orig_layers
            model.model.config.num_hidden_layers = n_layers
        else:
            model.model.layers = build_recycled_layers(orig_layers, a.mid_start, a.mid_end, r)
            model.model.config.num_hidden_layers = len(model.model.layers)
        eff_depth = n_layers + (r - 1) * (a.mid_end - a.mid_start)
        assert len(model.model.layers) == eff_depth, (len(model.model.layers), eff_depth)
        ppl_res = eval_ppl(model, tok, wiki_text, max_tokens=a.wiki_tokens)
        cos_res = eval_repeat_cosine(model, tok, a.mid_start, a.mid_end, r)
        gsm_res = eval_gsm8k(model, tok, limit=a.gsm_limit)
        peak_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
        results["runs"][f"R{r}"] = {
            "repeats": r, "effective_depth": eff_depth,
            "wiki": ppl_res, "gsm8k": gsm_res,
            "repeat_cos": cos_res, "peak_vram_mb": peak_mb,
        }
        print(f"[E0 {a.tag} R={r} eff={eff_depth}] ppl={ppl_res['ppl']} "
              f"gsm={gsm_res['correct']}/{gsm_res['n']} ({gsm_res['accuracy']}%) "
              f"tps={gsm_res['tps_nocache']} cos={cos_res} vram={peak_mb}MB", flush=True)

    model.model.layers = orig_layers
    model.model.config.num_hidden_layers = n_layers
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"[E0] saved -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
