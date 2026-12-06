"""E3 + E4 Conversion Kit: Convert any Llama-style dense LM (e.g. MiniCPM5-1B, 24L)
into a controlled Middle-Loop architecture with optional per-visit FiLM modulation.

Modes:
  dense          : 24L iso-param baseline (R=1, prelude+core+coda)
  unrolled       : 36L iso-depth baseline (copy core layers once, R=2 unshared)
  loop           : 24L params, shared core xR with random depth R~U{rmin..rmax} + per-visit aux loss
  loop_film      : E4 - shared core + learnable identity-init per-visit FiLM (gamma, beta), <0.1% params
  loop_film_rand : E4 control - frozen random FiLM perturbation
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
import copy
import json
import math
import os
import random
import re
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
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
    return val.rstrip("0").rstrip(".") if "." in val else val


class MiddleLoopWrapper(nn.Module):
    """Wraps a Llama-like CausalLM for middle-loop forward with per-visit supervision."""

    def __init__(
        self,
        base_lm: nn.Module,
        mid_start: int = 6,
        mid_end: int = 18,
        max_visits: int = 4,
        film_mode: str = "none",  # none | learnable | random
        unrolled_copy: bool = False,
        seed: int = 42,
    ):
        super().__init__()
        self.lm = base_lm
        self.mid_start = mid_start
        self.mid_end = mid_end
        self.film_mode = film_mode
        self.unrolled_copy = unrolled_copy

        inner = self._inner()
        d = inner.config.hidden_size
        self.hidden_size = d
        if unrolled_copy:
            self.extra_core = nn.ModuleList([
                copy.deepcopy(inner.layers[i]) for i in range(mid_start, mid_end)
            ])
        else:
            self.extra_core = None

        if film_mode == "learnable":
            # Identity init: gamma=1, beta=0
            self.film_gamma = nn.Parameter(torch.ones(max_visits, d, dtype=torch.bfloat16))
            self.film_beta = nn.Parameter(torch.zeros(max_visits, d, dtype=torch.bfloat16))
        elif film_mode == "random":
            g = torch.Generator().manual_seed(seed)
            self.register_buffer("film_gamma", (1.0 + 0.02 * torch.randn(max_visits, d, generator=g)).to(torch.bfloat16))
            self.register_buffer("film_beta", (0.02 * torch.randn(max_visits, d, generator=g)).to(torch.bfloat16))
        else:
            self.film_gamma = None
            self.film_beta = None

    def _inner(self):
        m = self.lm
        if hasattr(m, "base_model") and hasattr(m.base_model, "model"):
            m = m.base_model.model
        return m.model

    def _lm_head(self):
        m = self.lm
        if hasattr(m, "base_model") and hasattr(m.base_model, "model"):
            m = m.base_model.model
        return m.lm_head

    def _run_layer(self, layer, h, position_embeddings, causal_mask, position_ids):
        out = layer(
            h,
            attention_mask=causal_mask,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
            use_cache=False,
        )
        return out[0] if isinstance(out, tuple) else out

    def forward_visits(self, input_ids: torch.Tensor, visits: int = 2, return_all: bool = False):
        inner = self._inner()
        head = self._lm_head()
        bsz, seq = input_ids.shape
        dev = input_ids.device
        h = inner.embed_tokens(input_ids)
        position_ids = torch.arange(seq, device=dev).unsqueeze(0).expand(bsz, -1)
        position_embeddings = inner.rotary_emb(h, position_ids)
        # Standard additive causal mask [bsz, 1, seq, seq]
        causal = torch.triu(
            torch.full((seq, seq), float("-inf"), device=dev, dtype=h.dtype), diagonal=1
        ).unsqueeze(0).unsqueeze(0)

        for i in range(0, self.mid_start):
            h = self._run_layer(inner.layers[i], h, position_embeddings, causal, position_ids)

        visit_states = []
        visit_logits = []
        for v in range(visits):
            if self.unrolled_copy and v == 1 and self.extra_core is not None:
                block = self.extra_core
            else:
                block = [inner.layers[i] for i in range(self.mid_start, self.mid_end)]
            for lyr in block:
                h = self._run_layer(lyr, h, position_embeddings, causal, position_ids)
            if self.film_gamma is not None:
                gv = self.film_gamma[min(v, self.film_gamma.shape[0] - 1)].to(h.device, h.dtype)
                bv = self.film_beta[min(v, self.film_beta.shape[0] - 1)].to(h.device, h.dtype)
                h = h * gv + bv
            visit_states.append(h)
            if return_all or v == visits - 1:
                hc = h
                for i in range(self.mid_end, len(inner.layers)):
                    hc = self._run_layer(inner.layers[i], hc, position_embeddings, causal, position_ids)
                hc = inner.norm(hc)
                visit_logits.append(head(hc))

        return visit_logits, visit_states

    @torch.inference_mode()
    def greedy_generate(self, input_ids: torch.Tensor, visits: int, max_new: int, eos_id: int) -> torch.Tensor:
        cur = input_ids
        for _ in range(max_new):
            logits_list, _ = self.forward_visits(cur, visits=visits, return_all=False)
            nxt = logits_list[-1][:, -1, :].argmax(dim=-1, keepdim=True)
            cur = torch.cat([cur, nxt], dim=1)
            if int(nxt.item()) == eos_id:
                break
        return cur


@torch.inference_mode()
def eval_wiki_ppl(wrapper: MiddleLoopWrapper, tok, visits: int, seq_len: int = 384, max_tokens: int = 6144) -> dict:
    import pyarrow.parquet as pq
    tbl = pq.read_table(WIKI)
    text = "\n".join(str(x) for x in tbl.column("text").to_pylist() if str(x).strip())[:60_000]
    ids = tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"][0][:max_tokens]
    nll, cnt = 0.0, 0
    for i in range(0, len(ids) - 1, seq_len):
        chunk = ids[i:i + seq_len + 1].unsqueeze(0).cuda()
        if chunk.shape[1] < 2:
            continue
        logits_list, _ = wrapper.forward_visits(chunk[:, :-1], visits=visits, return_all=False)
        lg = logits_list[-1].float()
        nll += float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), chunk[:, 1:].reshape(-1), reduction="sum"))
        cnt += chunk.shape[1] - 1
    ce = nll / max(1, cnt)
    return {"ce": round(ce, 4), "ppl": round(math.exp(min(ce, 20.0)), 2), "tokens": cnt}


@torch.inference_mode()
def eval_collapse_metrics(wrapper: MiddleLoopWrapper, tok, visits: int) -> dict:
    if visits < 2:
        return {"delta_norm_ratio": [], "adj_cos": []}
    prompt = "Question: If 3 notebooks cost 15 dollars, how much do 7 notebooks cost?\nAnswer:"
    ids = tok(prompt, return_tensors="pt")["input_ids"].cuda()
    _, states = wrapper.forward_visits(ids, visits=visits, return_all=False)
    ratios, coss = [], []
    for a, b in zip(states[:-1], states[1:]):
        af, bf = a.float(), b.float()
        ratios.append(round(float((bf - af).norm() / (af.norm() + 1e-8)), 4))
        c = F.cosine_similarity(af.reshape(-1, af.shape[-1]), bf.reshape(-1, bf.shape[-1]), dim=-1).mean()
        coss.append(round(float(c), 5))
    return {"delta_norm_ratio": ratios, "adj_cos": coss}


@torch.inference_mode()
def eval_gsm8k(wrapper: MiddleLoopWrapper, tok, visits: int, limit: int = 50, max_new: int = 128) -> dict:
    qs = [json.loads(l) for l in open(GSM_Q, encoding="utf-8") if l.strip()][:limit]
    golds = {str(r["id"]): r["gold"] for r in (json.loads(l) for l in open(GSM_G, encoding="utf-8") if l.strip())}
    ok, toks = 0, 0
    t0 = time.time()
    for r in qs:
        p = f"Question: {r['question']}\nAnswer:"
        ids = tok(p, return_tensors="pt")["input_ids"].cuda()
        out = wrapper.greedy_generate(ids, visits=visits, max_new=max_new, eos_id=tok.eos_token_id)
        gen = out[0][ids.shape[1]:]
        toks += int(gen.shape[0])
        txt = tok.decode(gen, skip_special_tokens=True)
        g = numeric_answer(str(golds.get(str(r["id"]), "")).split("####")[-1])
        ok += int(numeric_answer(txt) == g and g != "")
    dt = max(1e-3, time.time() - t0)
    return {"correct": ok, "n": len(qs), "accuracy": round(100.0 * ok / max(1, len(qs)), 2),
            "tps_nocache": round(toks / dt, 2), "seconds": round(dt, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "base" / "openbmb" / "MiniCPM-5" / "MiniCPM5-1B"))
    ap.add_argument("--data", default=str(ROOT / "data" / "synthesis" / "generated" / "gen_stage3_cot.jsonl"))
    ap.add_argument("--mode", choices=["dense", "unrolled", "loop", "loop_film", "loop_film_rand"], required=True)
    ap.add_argument("--mid-start", type=int, default=6)
    ap.add_argument("--mid-end", type=int, default=18)
    ap.add_argument("--rmin", type=int, default=1)
    ap.add_argument("--rmax", type=int, default=3)
    ap.add_argument("--eval-visits", default="1,2,3")
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--aux-weight", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gsm-limit", type=int, default=50)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.reset_peak_memory_stats()

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).cuda()
    base = get_peft_model(base, LoraConfig(
        r=a.rank, lora_alpha=2 * a.rank, target_modules="all-linear",
        lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    ))
    film_mode = {"loop_film": "learnable", "loop_film_rand": "random"}.get(a.mode, "none")
    wrapper = MiddleLoopWrapper(
        base, mid_start=a.mid_start, mid_end=a.mid_end,
        max_visits=max(4, a.rmax + 1), film_mode=film_mode,
        unrolled_copy=(a.mode == "unrolled"), seed=a.seed,
    ).cuda()
    if wrapper.extra_core is not None:
        # Keep unrolled copy trainable only via existing LoRA params inside deepcopy
        for n, p in wrapper.extra_core.named_parameters():
            p.requires_grad_("lora_" in n)

    trainable = [p for p in wrapper.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in wrapper.parameters())
    print(f"[E3/E4 mode={a.mode} seed={a.seed}] trainable={n_train:,} / total={n_total:,} "
          f"({100.0*n_train/n_total:.3f}%)", flush=True)

    rows = [json.loads(l) for l in open(a.data, encoding="utf-8") if l.strip()]
    rng = random.Random(a.seed)
    rng.shuffle(rows)
    opt = torch.optim.AdamW(trainable, lr=a.lr)
    wrapper.train()
    cursor = 0
    losses_hist = []
    t_train = time.time()
    for step in range(1, a.steps + 1):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(a.grad_accum):
            if cursor >= len(rows):
                rng.shuffle(rows)
                cursor = 0
            txt = rows[cursor]["text"]
            cursor += 1
            ids = tok(txt, add_special_tokens=False, truncation=True,
                      max_length=a.max_length, return_tensors="pt")["input_ids"].cuda()
            if ids.shape[1] < 4:
                continue
            if a.mode == "dense":
                v = 1
                want_all = False
            elif a.mode == "unrolled":
                v = 2
                want_all = False
            else:
                v = rng.randint(a.rmin, a.rmax)
                want_all = (a.aux_weight > 0 and v > 1)
            logits_list, _ = wrapper.forward_visits(ids[:, :-1], visits=v, return_all=want_all)
            tgt = ids[:, 1:].reshape(-1)
            main_lg = logits_list[-1].float()
            loss = F.cross_entropy(main_lg.reshape(-1, main_lg.shape[-1]), tgt)
            if want_all and len(logits_list) > 1:
                aux = sum(
                    F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), tgt)
                    for lg in logits_list[:-1]
                ) / (len(logits_list) - 1)
                loss = loss + a.aux_weight * aux
            (loss / a.grad_accum).backward()
            step_loss += float(loss.detach()) / a.grad_accum
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        losses_hist.append(round(step_loss, 4))
        if step % 20 == 0 or step == 1:
            print(f"  step {step}/{a.steps} loss={step_loss:.4f}", flush=True)
    train_sec = round(time.time() - t_train, 1)
    peak_train_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)

    wrapper.eval()
    eval_vs = [1] if a.mode == "dense" else ([2] if a.mode == "unrolled" else [int(x) for x in a.eval_visits.split(",")])
    evals = {}
    for v in eval_vs:
        ppl = eval_wiki_ppl(wrapper, tok, visits=v)
        col = eval_collapse_metrics(wrapper, tok, visits=v)
        gsm = eval_gsm8k(wrapper, tok, visits=v, limit=a.gsm_limit)
        evals[f"R{v}"] = {"visits": v, "wiki": ppl, "collapse": col, "gsm8k": gsm}
        print(f"  [eval R={v}] ppl={ppl['ppl']} gsm={gsm['correct']}/{gsm['n']} ({gsm['accuracy']}%) "
              f"cos={col['adj_cos']} dnorm={col['delta_norm_ratio']}", flush=True)

    summary = {
        "mode": a.mode, "seed": a.seed, "model": a.model, "data": a.data,
        "steps": a.steps, "rank": a.rank, "lr": a.lr,
        "trainable_params": n_train, "total_params": n_total,
        "train_seconds": train_sec, "peak_train_vram_mb": peak_train_mb,
        "first_loss": losses_hist[0] if losses_hist else None,
        "last_loss": losses_hist[-1] if losses_hist else None,
        "evals": evals,
    }
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[E3/E4] saved -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
