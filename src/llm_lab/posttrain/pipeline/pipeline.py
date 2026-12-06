"""Generic post-training pipeline for small HF causal LMs (MiniCPM etc.).

Stages
------
  sft    LoRA SFT on leak-checked synthetic CoT data
  gspo   Group Sequence Policy Optimization with a verifiable numeric reward
  opd    on-policy distillation from a frozen copy of the base model
  mopd   mini on-policy distillation, algo=pg | topk
  eval   GSM8K numeric-answer evaluation (same prompt style as public_eval)

Everything is LoRA-only and batch=1-friendly so it fits a 16 GB card.

Examples
--------
  python pipeline.py sft  --model <dir> --out <adapter> --max_steps 30
  python pipeline.py eval --model <dir> [--adapter <adapter>] --limit 100
  python pipeline.py gspo --model <dir> --out <adapter> --steps 20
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
import random
import re
import sys
from decimal import Decimal
from typing import List, Tuple

import torch
import torch.nn.functional as F

DATA = str(ROOT / "data" / "synthesis" / "generated")
BENCH = str(ROOT / "data" / "benches" / "gsm8k.jsonl")
BENCH_GOLD = str(ROOT / "data" / "benches" / "gsm8k_gold.jsonl")
REPO = str(ROOT / "repos" / "Recurloop")


# --------------------------------------------------------------------------- #
# numeric answer (mirrors evaluation/score_corrections.py)
# --------------------------------------------------------------------------- #
def numeric_answer(text: str) -> str:
    text = text.replace("?", "-").replace(",", "")
    monetary = list(re.finditer(r"([-+]?\d+)\s+dollars?\s+and\s+(\d+)\s+cents?", text, re.I))
    numbers = list(re.finditer(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)", text))
    if not numbers:
        return text.strip()
    if monetary and monetary[-1].end() >= numbers[-1].end():
        value = Decimal(monetary[-1].group(1)) + Decimal(monetary[-1].group(2)) / 100
    else:
        value = Decimal(numbers[-1].group())
    return format(value.normalize(), "f")


def gsm8k_prefix() -> str:
    try:
        sys.path.insert(0, REPO)
        from evaluation.public_eval import _GSM8K_8SHOT  # type: ignore
        return _GSM8K_8SHOT
    except Exception:
        return ""


# --------------------------------------------------------------------------- #
# model / data helpers
# --------------------------------------------------------------------------- #
def load_model(path: str, adapter: str | None = None, train: bool = False,
               trust: bool = False):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=trust)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        path, trust_remote_code=trust, torch_dtype=dtype,
    )
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    if train:
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(
            r=8, lora_alpha=16, lora_dropout=0.05, bias="none",
            task_type="CAUSAL_LM", target_modules="all-linear",
        ))
        model.print_trainable_parameters()
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    model.eval() if not train else model.train()
    return model, tok


def read_jsonl(path: str, limit: int | None = None) -> List[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def encode(tok, text: str, max_len: int = 1024) -> torch.Tensor:
    ids = tok(text, return_tensors="pt", truncation=True, max_length=max_len).input_ids
    return ids


# --------------------------------------------------------------------------- #
# SFT
# --------------------------------------------------------------------------- #
def cmd_sft(a) -> None:
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    data = a.data or os.path.join(DATA, "gen_cot_full.jsonl")
    rows = read_jsonl(data, a.limit_rows)
    ds = Dataset.from_list([{"text": r["text"]} for r in rows])
    print(f"[sft] {len(rows)} rows from {data}", flush=True)
    model, tok = load_model(a.model, None, train=True, trust=a.trust_remote_code)
    cfg = SFTConfig(
        output_dir=a.out,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        max_steps=a.max_steps,
        learning_rate=a.lr,
        bf16=torch.cuda.is_available(),
        gradient_checkpointing=a.grad_ckpt,
        logging_steps=max(1, a.max_steps // 3),
        save_strategy="no",
        max_length=a.max_length,
        report_to="none",
        seed=20261205,
    )
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok)
    res = trainer.train()
    os.makedirs(a.out, exist_ok=True)
    model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    print(f"[sft] done loss={res.training_loss:.4f} -> {a.out}", flush=True)


# --------------------------------------------------------------------------- #
# logprob utilities
# --------------------------------------------------------------------------- #
def seq_logprobs(model, input_ids: torch.Tensor, start: int, grad: bool):
    """Log-probs of tokens [start:] given prefix, summed over the completion."""
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx:
        out = model(input_ids=input_ids, use_cache=False)
        logp = F.log_softmax(out.logits[:, :-1].float(), dim=-1)
        tgt = input_ids[:, 1:]
        gathered = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)[0]
    return gathered[start - 1:]  # token at index start is predicted by position start-1


def topk_kl_loss(model, teacher, input_ids: torch.Tensor, start: int, k: int):
    """Forward KL on the teacher's top-k support, summed over completion tokens."""
    with torch.no_grad():
        t_logits = teacher(input_ids=input_ids, use_cache=False).logits[:, :-1].float()
    s_logits = model(input_ids=input_ids, use_cache=False).logits[:, :-1].float()
    t_logp = F.log_softmax(t_logits, dim=-1)
    s_logp = F.log_softmax(s_logits, dim=-1)
    top = t_logp.topk(k, dim=-1).indices           # [1, T, k]
    tp = t_logp.gather(-1, top).exp()
    sp = s_logp.gather(-1, top)
    kl = (tp * (t_logp.gather(-1, top) - sp)).sum(-1)[0]
    return kl[start - 1:].sum()


# --------------------------------------------------------------------------- #
# GSPO
# --------------------------------------------------------------------------- #
def rollout(model, tok, prompts: List[str], group: int, max_new: int) -> List[List[str]]:
    outs = []
    for p in prompts:
        ids = encode(tok, p, 2048).to(model.device)
        with torch.no_grad():
            gen = model.generate(
                ids, attention_mask=torch.ones_like(ids),
                max_new_tokens=max_new, do_sample=True, temperature=1.0, top_p=1.0,
                num_return_sequences=group, pad_token_id=tok.pad_token_id,
            )
        outs.append([tok.decode(g[len(ids[0]):], skip_special_tokens=True) for g in gen])
    return outs


def group_advantages(rewards_per_prompt: List[List[float]]) -> List[float]:
    """Per-prompt group-normalized advantages (DeepSeekMath GRPO / GSPO)."""
    advs: List[float] = []
    for grp in rewards_per_prompt:
        rt = torch.tensor(grp, dtype=torch.float32)
        std = float(rt.std(unbiased=False)) if len(grp) > 1 else 0.0
        if std > 1e-8:
            g_adv = (rt - rt.mean()) / (std + 1e-4)
        else:
            g_adv = torch.zeros_like(rt)
        advs.extend(float(x) for x in g_adv)
    return advs


def _run_group_rl(a, mode: str) -> None:
    rows = read_jsonl(a.data, getattr(a, "limit_rows", None))
    model, tok = load_model(a.model, None, train=True, trust=a.trust_remote_code)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=a.lr)
    rng = random.Random(20261205)
    for step in range(a.steps):
        batch = rng.sample(rows, min(a.prompts, len(rows)))
        prompts = [f"Question: {r['question']}\nAnswer:" for r in batch]
        comps = rollout(model, tok, prompts, a.group, a.max_new)
        rewards_grouped: List[List[float]] = []
        all_rewards: List[float] = []
        seqs = []
        for r, grp in zip(batch, comps):
            gold = numeric_answer(str(r.get("gold", r.get("answer"))))
            g_r = []
            for c in grp:
                rv = 1.0 if numeric_answer(c) == gold else 0.0
                g_r.append(rv)
                all_rewards.append(rv)
                seqs.append((r, c))
            rewards_grouped.append(g_r)
        adv_list = group_advantages(rewards_grouped)
        adv = torch.tensor(adv_list, dtype=torch.float32, device=model.device)
        pass_rate = sum(all_rewards) / max(1, len(all_rewards))
        total_loss, n = 0.0, 0
        old = []
        for (r, c) in seqs:
            ids = encode(tok, f"Question: {r['question']}\nAnswer:{c}", a.max_length).to(model.device)
            start = len(encode(tok, f"Question: {r['question']}\nAnswer:", 2048)[0])
            if ids.shape[1] <= start:
                old.append(None); continue
            old.append(seq_logprobs(model, ids, start, grad=False).detach())
        for i, ((r, c), o) in enumerate(zip(seqs, old)):
            if o is None or len(o) == 0 or float(adv[i].abs()) == 0.0:
                continue
            ids = encode(tok, f"Question: {r['question']}\nAnswer:{c}", a.max_length).to(model.device)
            start = len(encode(tok, f"Question: {r['question']}\nAnswer:", 2048)[0])
            new = seq_logprobs(model, ids, start, grad=True)
            if len(new) != len(o):
                continue
            if mode == "gspo":
                # Sequence-level geometric-mean importance ratio with asymmetric clip
                s = torch.exp((new - o).mean().clamp(-10.0, 10.0))
                eps_lo = a.eps
                eps_hi = getattr(a, "eps_high", a.eps)
                obj = torch.min(s * adv[i], torch.clamp(s, 1.0 - eps_lo, 1.0 + eps_hi) * adv[i])
            else:
                # GRPO: token-level importance ratio clip
                r_tok = torch.exp((new - o).clamp(-10.0, 10.0))
                obj = torch.min(
                    r_tok * adv[i],
                    torch.clamp(r_tok, 1.0 - a.eps, 1.0 + a.eps) * adv[i],
                ).mean()
            loss = -obj / max(1, len(seqs))
            loss.backward()
            total_loss += float(loss.detach())
            n += 1
        if n > 0:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
        opt.zero_grad()
        adv_var = float(adv.var(unbiased=False)) if len(adv) > 1 else 0.0
        print(f"[{mode}] step={step+1}/{a.steps} reward={pass_rate:.3f} loss={total_loss:.4f} "
              f"adv_var={adv_var:.3f} active={n}/{len(seqs)}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    model.save_pretrained(a.out)
    print(f"[{mode}] adapter saved -> {a.out}", flush=True)


def cmd_gspo(a) -> None:
    _run_group_rl(a, "gspo")


def cmd_grpo(a) -> None:
    _run_group_rl(a, "grpo")


# --------------------------------------------------------------------------- #
# OPD / MOPD
# --------------------------------------------------------------------------- #
def cmd_opd(a) -> None:
    rows = read_jsonl(a.data, getattr(a, "limit_rows", None))
    model, tok = load_model(a.model, None, train=True, trust=a.trust_remote_code)
    use_self_teacher = (not a.teacher) or (os.path.abspath(a.teacher) == os.path.abspath(a.model))
    teacher = None
    if not use_self_teacher:
        teacher, _ = load_model(a.teacher, None, train=False, trust=a.trust_remote_code)
        for p in teacher.parameters():
            p.requires_grad_(False)
        teacher.eval()
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=a.lr)
    rng = random.Random(20261205)
    for step in range(a.steps):
        batch = rng.sample(rows, min(a.prompts, len(rows)))
        total, n = 0.0, 0
        for r in batch:
            prompt = f"Question: {r['question']}\nAnswer:"
            ids_p = encode(tok, prompt, 2048).to(model.device)
            with torch.no_grad():
                gen = model.generate(ids_p, max_new_tokens=a.max_new, do_sample=True,
                                     temperature=1.0, top_p=1.0, pad_token_id=tok.pad_token_id)
            comp = tok.decode(gen[0][len(ids_p[0]):], skip_special_tokens=True)
            ids = encode(tok, prompt + comp, a.max_length).to(model.device)
            start = len(ids_p[0])
            if ids.shape[1] <= start:
                continue
            with torch.no_grad():
                if use_self_teacher and hasattr(model, "disable_adapter"):
                    with model.disable_adapter():
                        t = seq_logprobs(model, ids, start, grad=False)
                else:
                    t = seq_logprobs(teacher or model, ids, start, grad=False)
            s = seq_logprobs(model, ids, start, grad=True)
            if a.kl == "reverse":
                loss = (s.exp() * (s - t)).sum()
            else:
                loss = (t.exp() * (t - s)).sum()
            loss = loss / max(1, a.prompts)
            loss.backward()
            total += float(loss.detach())
            n += 1
        if n > 0:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
        opt.zero_grad()
        print(f"[opd] step={step+1}/{a.steps} loss={total:.4f}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    model.save_pretrained(a.out)
    print(f"[opd] adapter saved -> {a.out}", flush=True)


def cmd_mopd(a) -> None:
    rows = read_jsonl(a.data, getattr(a, "limit_rows", None))
    model, tok = load_model(a.model, None, train=True, trust=a.trust_remote_code)
    use_self_teacher = (not a.teacher) or (os.path.abspath(a.teacher) == os.path.abspath(a.model))
    teacher = None
    if not use_self_teacher:
        teacher, _ = load_model(a.teacher, None, train=False, trust=a.trust_remote_code)
        for p in teacher.parameters():
            p.requires_grad_(False)
        teacher.eval()
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=a.lr)
    rng = random.Random(20261205)
    for step in range(a.steps):
        batch = rng.sample(rows, min(a.prompts, len(rows)))
        total, n = 0.0, 0
        for r in batch:
            prompt = f"Question: {r['question']}\nAnswer:"
            ids_p = encode(tok, prompt, 2048).to(model.device)
            with torch.no_grad():
                gen = model.generate(ids_p, max_new_tokens=a.max_new, do_sample=True,
                                     temperature=1.0, top_p=1.0, pad_token_id=tok.pad_token_id)
            comp = tok.decode(gen[0][len(ids_p[0]):], skip_special_tokens=True)
            ids = encode(tok, prompt + comp, a.max_length).to(model.device)
            start = len(ids_p[0])
            if ids.shape[1] <= start:
                continue
            if a.algo == "topk":
                if use_self_teacher and hasattr(model, "disable_adapter"):
                    with torch.no_grad(), model.disable_adapter():
                        t_logits = model(input_ids=ids).logits[:, :-1].float()
                    s_logits = model(input_ids=ids).logits[:, :-1].float()
                    t_logp = F.log_softmax(t_logits, dim=-1)
                    s_logp = F.log_softmax(s_logits, dim=-1)
                    top = t_logp.topk(a.topk, dim=-1).indices
                    tp = t_logp.gather(-1, top).exp()
                    sp = s_logp.gather(-1, top)
                    loss = (tp * (t_logp.gather(-1, top) - sp)).sum(-1)[0][start - 1:].sum()
                else:
                    loss = topk_kl_loss(model, teacher or model, ids, start, a.topk)
            else:
                with torch.no_grad():
                    if use_self_teacher and hasattr(model, "disable_adapter"):
                        with model.disable_adapter():
                            t = seq_logprobs(model, ids, start, grad=False)
                    else:
                        t = seq_logprobs(teacher or model, ids, start, grad=False)
                s = seq_logprobs(model, ids, start, grad=True)
                gap = (t - s).mean().detach()
                loss = -(gap * s.sum())
            loss = loss / max(1, a.prompts)
            loss.backward()
            total += float(loss.detach())
            n += 1
        if n > 0:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
        opt.zero_grad()
        print(f"[mopd-{a.algo}] step={step+1}/{a.steps} loss={total:.4f}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    model.save_pretrained(a.out)
    print(f"[mopd-{a.algo}] adapter saved -> {a.out}", flush=True)


# --------------------------------------------------------------------------- #
# eval
# --------------------------------------------------------------------------- #
@torch.no_grad()
def cmd_eval(a) -> None:
    model, tok = load_model(a.model, a.adapter, train=False, trust=a.trust_remote_code)
    rows = read_jsonl(BENCH, a.limit)
    golds = {}
    if os.path.exists(BENCH_GOLD):
        golds = {r["id"]: r["gold"] for r in read_jsonl(BENCH_GOLD)}
    prefix = "" if a.zero_shot else gsm8k_prefix()
    correct, unparsed = 0, 0
    for i, r in enumerate(rows):
        prompt = f"{prefix}Question: {r['question']}\nAnswer:"
        ids = encode(tok, prompt, a.max_length).to(model.device)
        gen = model.generate(ids, max_new_tokens=a.max_new, do_sample=False,
                             pad_token_id=tok.pad_token_id)
        text = tok.decode(gen[0][len(ids[0]):], skip_special_tokens=True)
        pred = numeric_answer(text)
        gold_raw = golds.get(str(r["id"]), r.get("gold", r.get("answer", "")))
        gold = numeric_answer(str(gold_raw).split("####")[-1])
        ok = pred == gold
        correct += ok
        if not ok and not any(ch.isdigit() for ch in text):
            unparsed += 1
        if (i + 1) % 25 == 0:
            print(f"[eval] {i+1}/{len(rows)} acc={correct/(i+1):.3f}", flush=True)
    acc = 100.0 * correct / max(1, len(rows))
    res = {"model": a.model, "adapter": a.adapter, "limit": len(rows),
           "correct": correct, "accuracy": round(acc, 2),
           "no_digit_outputs": unparsed}
    print(f"[eval] {correct}/{len(rows)} = {acc:.2f}% (no-digit {unparsed})", flush=True)
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(res, open(a.out, "w", encoding="utf-8"), indent=2)


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--model", required=True)
        p.add_argument("--trust_remote_code", action="store_true")
        p.add_argument("--max_length", type=int, default=512)

    s = sub.add_parser("sft"); common(s)
    s.add_argument("--data"); s.add_argument("--out", required=True)
    s.add_argument("--max_steps", type=int, default=30)
    s.add_argument("--lr", type=float, default=2e-5)
    s.add_argument("--limit_rows", type=int, default=None)
    s.add_argument("--grad_ckpt", action="store_true")

    gr = sub.add_parser("grpo"); common(gr)
    gr.add_argument("--data", default=os.path.join(DATA, "gen_stage3_cot.jsonl"))
    gr.add_argument("--out", required=True)
    gr.add_argument("--steps", type=int, default=20)
    gr.add_argument("--prompts", type=int, default=4)
    gr.add_argument("--group", type=int, default=8)
    gr.add_argument("--max_new", type=int, default=64)
    gr.add_argument("--lr", type=float, default=1e-5)
    gr.add_argument("--eps", type=float, default=0.2)
    gr.add_argument("--limit_rows", type=int, default=2000)

    g = sub.add_parser("gspo"); common(g)
    g.add_argument("--data", default=os.path.join(DATA, "gen_stage3_cot.jsonl"))
    g.add_argument("--out", required=True)
    g.add_argument("--steps", type=int, default=20)
    g.add_argument("--prompts", type=int, default=4)
    g.add_argument("--group", type=int, default=8)
    g.add_argument("--max_new", type=int, default=64)
    g.add_argument("--lr", type=float, default=1e-5)
    g.add_argument("--eps", type=float, default=3e-4)
    g.add_argument("--eps_high", type=float, default=4e-4)
    g.add_argument("--limit_rows", type=int, default=2000)

    o = sub.add_parser("opd"); common(o)
    o.add_argument("--data", default=os.path.join(DATA, "gen_stage3_cot.jsonl"))
    o.add_argument("--out", required=True); o.add_argument("--teacher")
    o.add_argument("--steps", type=int, default=20); o.add_argument("--prompts", type=int, default=4)
    o.add_argument("--max_new", type=int, default=64); o.add_argument("--lr", type=float, default=1e-5)
    o.add_argument("--kl", choices=["forward", "reverse"], default="reverse")

    m = sub.add_parser("mopd"); common(m)
    m.add_argument("--algo", choices=["pg", "topk"], default="pg")
    m.add_argument("--data", default=os.path.join(DATA, "gen_stage3_cot.jsonl"))
    m.add_argument("--out", required=True); m.add_argument("--teacher")
    m.add_argument("--steps", type=int, default=10); m.add_argument("--prompts", type=int, default=4)
    m.add_argument("--max_new", type=int, default=64); m.add_argument("--lr", type=float, default=1e-5)
    m.add_argument("--topk", type=int, default=16)

    e = sub.add_parser("eval"); common(e)
    e.add_argument("--adapter"); e.add_argument("--limit", type=int, default=100)
    e.add_argument("--max_new", type=int, default=512)
    e.add_argument("--zero_shot", action="store_true")
    e.add_argument("--out")

    a = ap.parse_args()
    {"sft": cmd_sft, "grpo": cmd_grpo, "gspo": cmd_gspo, "opd": cmd_opd,
     "mopd": cmd_mopd, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
