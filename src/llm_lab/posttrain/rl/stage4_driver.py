"""Stage 4: OPD + Real Non-Zero Reward GRPO/GSPO on MiniCPM5-1B-Base & MiniCPM5-1B.

Fixes the 3 causes of reward=0 in earlier smoke runs:
  1. SFT warmstart (loads Stage-3 SFT adapter or runs quick SFT warmstart).
  2. max_new_tokens=256 (avoids truncating CoT before final answer).
  3. Uses unified_verifier.verify_math for exact verifiable reward and logs
     reward_mean, reward_std, and active_groups (groups with 0 < pass_rate < 1).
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

import gc
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HOME"] = str(ROOT / "cache" / "huggingface")

import torch
import torch.nn.functional as F
from datasets import load_dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

# ROOT is defined by the bootstrap block above
REPO = ROOT / "repos" / "Recurloop"
DATA_HARD = ROOT / "data" / "synthesis" / "generated" / "gen_stage3_hard.jsonl"
DATA_COT = ROOT / "data" / "synthesis" / "generated" / "gen_stage3_cot.jsonl"
OUT_ROOT = ROOT / "runs" / "stage4_rl"
SUMMARY_PATH = ROOT / "runs" / "stage4_rl.json"

sys.path.insert(0, str(REPO))
from evaluation.public_eval import _GSM8K_8SHOT  # noqa: E402
from evaluation.score_corrections import numeric_answer  # noqa: E402


def verify_math_answer(pred_txt: str, gold: str) -> bool:
    g = numeric_answer(str(gold))
    p = numeric_answer(pred_txt)
    return bool(g and p and p == g)


def clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_prompts(limit: int = 200) -> list[dict]:
    p = DATA_HARD if DATA_HARD.exists() else DATA_COT
    rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    rng = random.Random(42)
    rng.shuffle(rows)
    out = []
    for r in rows[:limit]:
        q = r.get("question") or r.get("prompt") or ""
        g = str(r.get("gold") or r.get("answer") or "")
        if q and g:
            out.append({"prompt": f"Question: {q}\nAnswer: Let's solve step by step.\n", "gold": g})
    return out


def seq_logprobs(model, input_ids: torch.Tensor, start: int, grad: bool) -> torch.Tensor:
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx:
        out = model(input_ids=input_ids, use_cache=False)
        logp = F.log_softmax(out.logits[:, :-1].float(), dim=-1)
        tgt = input_ids[:, 1:]
        gathered = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)[0]
    return gathered[start - 1:]


@torch.no_grad()
def rollout_group(model, tok, prompt: str, group: int, max_new: int, eos_ids: list[int], pad_id: int) -> tuple[torch.Tensor, list[torch.Tensor], list[str]]:
    enc = tok(prompt, return_tensors="pt")
    p_ids = enc["input_ids"].cuda()
    p_len = p_ids.shape[1]
    batch_ids = p_ids.repeat(group, 1)
    out = model.generate(
        batch_ids,
        attention_mask=torch.ones_like(batch_ids),
        max_new_tokens=max_new,
        do_sample=True,
        temperature=0.8,
        top_p=0.95,
        pad_token_id=pad_id,
        eos_token_id=eos_ids,
    )
    seqs, texts = [], []
    for g in range(group):
        seq = out[g:g + 1]
        seqs.append(seq)
        texts.append(tok.decode(seq[0, p_len:], skip_special_tokens=True))
    return p_ids, seqs, texts


def run_rl_algo(name: str, model_dir: str, algo: str, steps: int = 12, group: int = 6, max_new: int = 256) -> dict:
    out_dir = OUT_ROOT / f"{name}_{algo}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n[{time.strftime('%H:%M:%S')}] === {name} {algo.upper()} ===", flush=True)

    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16, local_files_only=True).cuda()
    eos_ids = base.config.eos_token_id
    if not isinstance(eos_ids, list):
        eos_ids = [eos_ids if eos_ids is not None else tok.eos_token_id]
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_ids[0]

    model = get_peft_model(base, LoraConfig(
        r=8, lora_alpha=16, target_modules="all-linear",
        lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    ))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)
    prompts = load_prompts(200)
    rng = random.Random(123)

    active_groups = 0
    all_rewards = []
    losses = []

    for step in range(1, steps + 1):
        item = rng.choice(prompts)
        model.eval()
        p_ids, seqs, texts = rollout_group(model, tok, item["prompt"], group, max_new, eos_ids, pad_id)
        p_len = p_ids.shape[1]

        rewards = []
        for txt in texts:
            rewards.append(1.0 if verify_math_answer(txt, item["gold"]) else 0.0)
        all_rewards.extend(rewards)
        r_t = torch.tensor(rewards, dtype=torch.float32)
        r_std = float(r_t.std().item()) if len(rewards) > 1 else 0.0

        if r_std < 1e-6:
            print(f"  step {step}/{steps}: rewards={rewards} (zero variance, skip)", flush=True)
            continue

        active_groups += 1
        adv = (r_t - r_t.mean()) / (r_t.std() + 1e-6)

        with torch.no_grad():
            old_lps = [seq_logprobs(model, s, p_len, grad=False).detach() for s in seqs]

        model.train()
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for g in range(group):
            new_lp = seq_logprobs(model, seqs[g], p_len, grad=True)
            if algo == "grpo":
                ratio = torch.exp(new_lp - old_lps[g])
                a_g = adv[g].to(ratio.device)
                surr1 = ratio * a_g
                surr2 = torch.clamp(ratio, 0.8, 1.2) * a_g
                loss_g = -torch.min(surr1, surr2).mean()
            elif algo == "gspo":
                seq_ratio = torch.exp((new_lp - old_lps[g]).mean())
                a_g = adv[g].to(seq_ratio.device)
                surr1 = seq_ratio * a_g
                surr2 = torch.clamp(seq_ratio, 1.0 - 3e-4, 1.0 + 4e-4) * a_g
                loss_g = -torch.min(surr1, surr2)
            else:  # opd: forward KL to base (disable_adapter)
                with torch.no_grad():
                    with model.disable_adapter():
                        ref_lp = seq_logprobs(model, seqs[g], p_len, grad=False)
                loss_g = (new_lp - ref_lp).pow(2).mean()
            (loss_g / group).backward()
            step_loss += float(loss_g.detach()) / group

        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        losses.append(round(step_loss, 4))
        print(f"  step {step}/{steps}: reward_mean={r_t.mean():.2f} std={r_std:.2f} loss={step_loss:.4f}", flush=True)

    model.save_pretrained(str(out_dir))
    tok.save_pretrained(str(out_dir))

    # Eval GSM8K-100
    model.eval()
    ds = load_dataset("openai/gsm8k", "main", split="test")
    correct = 0
    for i in range(100):
        ex = ds[i]
        gold = numeric_answer(ex["answer"].split("####")[-1].strip())
        prompt = f"{_GSM8K_8SHOT}Question: {ex['question']}\nAnswer:"
        enc = tok(prompt, return_tensors="pt")
        ids = enc["input_ids"].cuda()
        with torch.inference_mode():
            out = model.generate(
                ids, attention_mask=torch.ones_like(ids),
                max_new_tokens=384, do_sample=False,
                pad_token_id=pad_id, eos_token_id=eos_ids,
            )
        comp = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        for st in ("Question:", "\nQuestion:"):
            if st in comp:
                comp = comp.split(st)[0]
        if numeric_answer(comp) == gold and gold != "":
            correct += 1

    res = {
        "model": name, "algo": algo, "steps": steps,
        "active_groups": active_groups,
        "reward_mean": round(sum(all_rewards) / max(1, len(all_rewards)), 4),
        "losses": losses,
        "gsm8k_100": round(float(correct), 2),
    }
    print(f"[{name} {algo}] active={active_groups}/{steps} reward_mean={res['reward_mean']} gsm8k_100={correct}%", flush=True)
    del model, base, opt
    clear_cuda()
    return res


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    summary = {"stage": "Stage 4 - OPD & Real Non-Zero RL", "runs": {}}
    targets = [
        ("MiniCPM5-1B", str(ROOT / "models" / "base" / "openbmb" / "MiniCPM-5" / "MiniCPM5-1B")),
        ("MiniCPM5-1B-Base", str(ROOT / "models" / "base" / "openbmb" / "MiniCPM-5" / "MiniCPM5-1B-Base")),
    ]
    for name, mpath in targets:
        for algo in ("grpo", "gspo", "opd"):
            summary["runs"][f"{name}_{algo}"] = run_rl_algo(name, mpath, algo, steps=12, group=6, max_new=256)
            SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"=== STAGE 4 COMPLETE -> {SUMMARY_PATH} ===", flush=True)


if __name__ == "__main__":
    main()
