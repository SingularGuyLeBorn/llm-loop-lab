"""E2: Cross-family Loop Collapse Diagnostic (zero-training, pure inference).

Measures per-depth / per-visit refinement vs identity collapse across released
looped LM families:
  1. Recurloop-766M (depth 1..12, passes 1..3) -> logits JS divergence + top-1 flip rate
  2. LoopTitan-Looped-1.3B-A0.2B-Muon (num_visits 1..4) -> logits JS + top-1 flip rate
  3. Ouro-1.4B & Ouro-1.4B-Thinking (recurrent step hooks or exit logits if exposed)
  4. LFM3-1.7B-Looped (layer hidden-state delta norm & cosine)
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
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast

# ROOT is defined by the bootstrap block above
PROMPTS = [
    "Question: A bakery makes 48 muffins in the morning and sells 19 before noon. In the afternoon it bakes 24 more. How many muffins does it have?\nAnswer: Step 1:",
    "Question: What is the remainder when 7^12 is divided by 5?\nAnswer: By pattern of powers,",
    "Question: Solve for x: 3x + 14 = 41.\nAnswer: Subtract 14 from both sides to get",
    "Question: If a train travels at 75 km/h for 2 hours and 20 minutes, how many kilometers does it cover?\nAnswer:",
    "Problem:\nFind the sum of all positive integers n such that n divides 18.\n\nSolution:",
]


def js_div(logits_a: torch.Tensor, logits_b: torch.Tensor) -> float:
    pa = F.softmax(logits_a.float(), dim=-1).clamp_min(1e-10)
    pb = F.softmax(logits_b.float(), dim=-1).clamp_min(1e-10)
    m = 0.5 * (pa + pb)
    js = 0.5 * (pa * (pa.log() - m.log())).sum(-1) + 0.5 * (pb * (pb.log() - m.log())).sum(-1)
    return float(js.mean())


def compare_logits_trajectory(traj: list[torch.Tensor], labels: list[str]) -> list[dict]:
    rows = []
    final_top1 = traj[-1].argmax(dim=-1)
    for i in range(len(traj)):
        top1 = traj[i].argmax(dim=-1)
        agree_final = float((top1 == final_top1).float().mean())
        entry = {"step": labels[i], "top1_agree_with_last": round(agree_final, 4)}
        if i > 0:
            prev_top1 = traj[i - 1].argmax(dim=-1)
            entry["adj_js_div"] = round(js_div(traj[i - 1], traj[i]), 5)
            entry["adj_flip_rate"] = round(float((top1 != prev_top1).float().mean()), 4)
        rows.append(entry)
    return rows


@torch.inference_mode()
def diag_recurloop() -> dict:
    model_dir = str(ROOT / "models" / "base" / "Recurloop" / "Recurloop-766M")
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, trust_remote_code=True, torch_dtype=torch.bfloat16
    ).cuda().eval()
    depths = [1, 2, 4, 6, 8, 10, 12]
    all_traj = [[] for _ in depths]
    for p in PROMPTS:
        ids = tok(p, return_tensors="pt", add_special_tokens=False)["input_ids"].cuda()
        for di, d in enumerate(depths):
            lg = model(input_ids=ids, depth=d, passes=2, use_cache=False).logits[0, -16:].float().cpu()
            all_traj[di].append(lg)
    merged = [torch.cat(chunks, dim=0) for chunks in all_traj]
    depth_stats = compare_logits_trajectory(merged, [f"d{d}" for d in depths])

    passes_list = [1, 2, 3, 4]
    p_traj = [[] for _ in passes_list]
    for p in PROMPTS:
        ids = tok(p, return_tensors="pt", add_special_tokens=False)["input_ids"].cuda()
        for pi, pv in enumerate(passes_list):
            lg = model(input_ids=ids, depth=8, passes=pv, use_cache=False).logits[0, -16:].float().cpu()
            p_traj[pi].append(lg)
    p_merged = [torch.cat(chunks, dim=0) for chunks in p_traj]
    pass_stats = compare_logits_trajectory(p_merged, [f"p{pv}" for pv in passes_list])

    del model
    torch.cuda.empty_cache()
    return {"depth_axis_p2": depth_stats, "passes_axis_d8": pass_stats}


@torch.inference_mode()
def diag_looptitan() -> dict:
    sys.path.insert(0, str(ROOT / "src" / "llm_lab" / "pretrain" / "looptitan"))
    from eval_release import build_model
    d = ROOT / "models" / "base" / "NaturalScale" / "LoopTitan" / "LoopTitan-Looped-1.3B-A0.2B-Muon"
    tok_p = d / "tokenizer.json"
    if not tok_p.exists():
        tok_p = ROOT / "models" / "base" / "NaturalScale" / "LoopTitan" / "LoopTitan-MoE12-Revisit-1.3B-A0.3B-Muon" / "tokenizer.json"
    tok = PreTrainedTokenizerFast(tokenizer_file=str(tok_p))
    _, model = build_model(d, "cuda", torch.bfloat16)
    visits = [1, 2, 3, 4]
    traj = [[] for _ in visits]
    for p in PROMPTS:
        ids = tok(p, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
        for vi, v in enumerate(visits):
            lg = model(ids, num_visits=v).logits[0, -16:].float().cpu()
            traj[vi].append(lg)
    stats = compare_logits_trajectory([torch.cat(c, dim=0) for c in traj], [f"v{v}" for v in visits])
    del model
    torch.cuda.empty_cache()
    return {"visits_axis": stats}


@torch.inference_mode()
def diag_hf_hidden(model_dir: Path, tag: str) -> dict:
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), trust_remote_code=True, torch_dtype=torch.bfloat16
    ).cuda().eval()
    ids = tok(PROMPTS[0], return_tensors="pt", add_special_tokens=False)["input_ids"].cuda()
    try:
        out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
        hs = out.hidden_states
    except Exception as e:
        del model; torch.cuda.empty_cache()
        return {"error": str(e)}
    if not hs or len(hs) < 2:
        del model; torch.cuda.empty_cache()
        return {"n_hidden_states": 0 if not hs else len(hs)}
    deltas = []
    for i in range(1, len(hs)):
        a, b = hs[i - 1].float(), hs[i].float()
        dn = float((b - a).norm() / (a.norm() + 1e-8))
        cs = float(F.cosine_similarity(a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1]), dim=-1).mean())
        deltas.append({"transition": f"{i-1}->{i}", "rel_delta_norm": round(dn, 4), "cos": round(cs, 5)})
    mean_tail_cos = round(sum(x["cos"] for x in deltas[-6:]) / max(1, len(deltas[-6:])), 5)
    del model
    torch.cuda.empty_cache()
    return {"n_states": len(hs), "mean_last6_cos": mean_tail_cos, "transitions": deltas}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "runs" / "eval_results" / "e2_collapse_diag.json"))
    a = ap.parse_args()

    res = {"experiment": "E2_cross_family_collapse_diag", "families": {}}
    for name, fn in [
        ("Recurloop-766M", diag_recurloop),
        ("LoopTitan-Looped-1.3B", diag_looptitan),
        ("Ouro-1.4B", lambda: diag_hf_hidden(ROOT / "models" / "base" / "ByteDance" / "Ouro" / "Ouro-1.4B", "Ouro-1.4B")),
        ("Ouro-1.4B-Thinking", lambda: diag_hf_hidden(ROOT / "models" / "base" / "ByteDance" / "Ouro" / "Ouro-1.4B-Thinking", "Ouro-1.4B-Thinking")),
        ("LFM3-1.7B-Looped", lambda: diag_hf_hidden(ROOT / "models" / "base" / "vaultpls" / "LFM3" / "LFM3-1.7B-Looped", "LFM3-1.7B-Looped")),
        ("HRM-Text-1B", lambda: diag_hf_hidden(ROOT / "models" / "base" / "sapientinc" / "HRM" / "HRM-Text-1B", "HRM-Text-1B")),
    ]:
        try:
            print(f"[E2] running {name}...", flush=True)
            res["families"][name] = fn()
            print(f"[E2] done {name}", flush=True)
        except Exception as e:
            print(f"[E2] error {name}: {e}", flush=True)
            res["families"][name] = {"error": str(e)}

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"[E2] saved -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
