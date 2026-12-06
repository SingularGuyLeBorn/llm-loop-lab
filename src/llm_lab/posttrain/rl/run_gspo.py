"""Group Sequence Policy Optimization (GSPO) with LoRA.

Self-contained reference implementation of GSPO (Qwen team, "Group Sequence
Policy Optimization"), i.e. GRPO with a *sequence-level* importance ratio and
sequence-level clipping:

    s_i   = exp( mean_t [ log pi_theta(y_it | x, y_i,<t)
                          - log pi_old(y_it | x, y_i,<t) ] )
    L     = -mean_i min( s_i * A_i, clip(s_i, 1-eps_low, 1+eps_high) * A_i )

with A_i the group-normalized (mean/std) reward inside a group of G rollouts
sampled from the same prompt.

Notes
-----
* Rollout: G completions per prompt, 4 prompts, max_new_tokens=16.
* Reward: rule based (numeric/digit + length), same idea as
  src/llm_lab/posttrain/rl/run_rl.py.
* pi_old is captured with no_grad *before* the optimizer step of that round,
  so the ratio is exactly 1 at the start of the round (up to numerics).
* LoRA r=8, bf16, CUDA. Only LoRA parameters are optimized.

Usage
-----
    python run_gspo.py --model <hf-id-or-local-dir> --max_steps 2
"""

from __future__ import annotations

import argparse
import os
import random
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

# "Implicit" default model choice for this experiment.
DEFAULT_MODEL = os.environ.get("GSPO_MODEL", "opencode/deepseek-v4.1-flash-free")

DEFAULT_PROMPTS: List[str] = [
    "Question: What is 3 + 4?\nAnswer:",
    "Question: What is 5 + 2?\nAnswer:",
    "Question: What is 6 + 1?\nAnswer:",
    "Question: What is 9 - 3?\nAnswer:",
]

Seq = Tuple[List[int], List[int]]  # (prompt_ids, completion_ids)


# --------------------------------------------------------------------------- #
# Reward (rule based, mirrors src/llm_lab/posttrain/rl/run_rl.py)
# --------------------------------------------------------------------------- #
def reward_len_and_digit(completion: str, prompt: str = "") -> float:
    """Verifiable arithmetic reward: 1.0 iff the final number in the
    completion matches the answer to the simple question in the prompt.
    Falls back to a digit/length signal when the prompt has no arithmetic."""
    import re
    m = re.search(r"What is\s+(-?\d+)\s*([+\-*/])\s*(-?\d+)", prompt)
    if m:
        a, op, b = int(m.group(1)), m.group(2), int(m.group(3))
        gold = {"+": a + b, "-": a - b, "*": a * b,
                "/": a / b}[op]
        nums = re.findall(r"-?\d+(?:\.\d+)?", completion.replace(",", ""))
        if nums:
            try:
                return 1.0 if abs(float(nums[-1]) - float(gold)) < 1e-6 else 0.0
            except ValueError:
                pass
    score = 0.0
    if any(ch.isdigit() for ch in completion):
        score += 0.5
    if 5 <= len(completion) <= 100:
        score += 0.5
    return score


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def is_offline() -> bool:
    return os.environ.get("HF_HUB_OFFLINE", "0").strip().lower() in {"1", "true", "yes", "on"}


def format_prompt(tokenizer, text: str) -> str:
    """Apply the chat template when the checkpoint ships one."""
    if getattr(tokenizer, "chat_template", None):
        messages = [{"role": "user", "content": text}]
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    return text


def trim_completion(ids: List[int], eos_id: int, pad_id: int) -> List[int]:
    if eos_id in ids:
        ids = ids[: ids.index(eos_id)]
    while ids and ids[-1] == pad_id:
        ids.pop()
    return ids


@torch.no_grad()
def rollout_group(
    model,
    tokenizer,
    prompt_text: str,
    group_size: int,
    max_new_tokens: int,
    temperature: float,
) -> Tuple[List[int], List[List[int]]]:
    """Sample `group_size` completions for one prompt. Returns (prompt_ids, completions)."""
    enc = tokenizer([prompt_text], return_tensors="pt", padding=False)
    enc = {k: v.to(model.device) for k, v in enc.items()}
    prompt_ids: List[int] = enc["input_ids"][0].tolist()
    prompt_len = len(prompt_ids)

    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=max(temperature, 1e-5),
        top_p=1.0,
        num_return_sequences=group_size,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    out = model.generate(**enc, **gen_kwargs)
    new_tokens = out[:, prompt_len:]

    completions: List[List[int]] = []
    for row in new_tokens:
        ids = trim_completion(
            row.tolist(),
            eos_id=tokenizer.eos_token_id,
            pad_id=tokenizer.pad_token_id,
        )
        if not ids:  # degenerate empty sample: keep one token so logp is defined
            ids = [tokenizer.eos_token_id]
        completions.append(ids)
    return prompt_ids, completions


def sequence_logprobs(
    model,
    tokenizer,
    seqs: Sequence[Seq],
    requires_grad: bool,
) -> List[torch.Tensor]:
    """Per-token log pi(y_it | x, y_i,<t) for each sequence, as 1-D tensors."""
    device = next(model.parameters()).device
    ctx = torch.enable_grad() if requires_grad else torch.no_grad()
    result: List[torch.Tensor] = []
    # Recurloop's modelling code cannot score padded batches with mixed lengths,
    # so score one sequence at a time (batch size 1).
    for p, c in seqs:
        ids = torch.tensor([p + c], dtype=torch.long, device=device)
        with ctx:
            logits = model(input_ids=ids).logits
        start = len(p) - 1
        step_logits = logits[0, start : start + len(c)].float()
        log_probs = F.log_softmax(step_logits, dim=-1)
        targets = torch.tensor(c, dtype=torch.long, device=device).unsqueeze(-1)
        result.append(log_probs.gather(-1, targets).squeeze(-1))
    return result


def group_advantages(rewards: Sequence[float], eps: float = 1e-6) -> List[float]:
    t = torch.tensor(list(rewards), dtype=torch.float32)
    if t.numel() <= 1:
        return [0.0] * len(rewards)
    mean = t.mean()
    std = t.std(unbiased=False)
    adv = (t - mean) / (std + eps)
    return adv.tolist()


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def build_model_and_tokenizer(args):
    offline = is_offline()
    load_kwargs: Dict[str, object] = {
        "trust_remote_code": True,
        "torch_dtype": torch.bfloat16,
    }
    if offline:
        # HF_HUB_OFFLINE is honored explicitly so we never touch the network.
        load_kwargs["local_files_only"] = True

    print(
        f"[GSPO] Loading {args.model} (offline={offline}, bf16, trust_remote_code=True)",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=True,
        local_files_only=offline,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)

    # Some custom/recurrent configs (e.g. core_depth) do not expose
    # num_hidden_layers, which PEFT/TRL helpers expect.
    if not getattr(model.config, "num_hidden_layers", None):
        model.config.num_hidden_layers = getattr(model.config, "core_depth", 8)

    model.config.use_cache = False
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.use_cache = True

    model = model.to("cuda")

    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules="all-linear",
        lora_dropout=0.0,  # deterministic forwards: old/current logp must match
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model, tokenizer


def train(args) -> None:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    model, tokenizer = build_model_and_tokenizer(args)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), eps=1e-8)

    prompts = DEFAULT_PROMPTS[: max(1, args.num_prompts)]
    print(
        f"[GSPO] prompts={len(prompts)} G={args.group_size} "
        f"max_new_tokens={args.max_new_tokens} max_steps={args.max_steps} "
        f"eps_low={args.eps_low} eps_high={args.eps_high}",
        flush=True,
    )

    for step in range(1, args.max_steps + 1):
        # ---------------- rollout (pi_old policy) ----------------
        model.eval()
        model.config.use_cache = True
        groups: List[Dict[str, object]] = []
        all_rewards: List[float] = []

        for prompt in prompts:
            prompt_text = format_prompt(tokenizer, prompt)
            prompt_ids, completions = rollout_group(
                model,
                tokenizer,
                prompt_text,
                group_size=args.group_size,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
            )
            texts = [tokenizer.decode(c, skip_special_tokens=True) for c in completions]
            rewards = [reward_len_and_digit(t, prompt) for t in texts]
            advs = group_advantages(rewards)
            groups.append(
                {
                    "seqs": [(prompt_ids, c) for c in completions],
                    "texts": texts,
                    "rewards": rewards,
                    "advs": advs,
                }
            )
            all_rewards.extend(rewards)

        # ---------------- pi_old logprobs (no grad, pre-step) ----------------
        model.config.use_cache = False
        with torch.no_grad():
            for group in groups:
                old = sequence_logprobs(
                    model, tokenizer, group["seqs"], requires_grad=False
                )
                group["old"] = [lp.detach() for lp in old]

        # ---------------- GSPO update ----------------
        model.train()
        optimizer.zero_grad(set_to_none=True)

        step_loss = 0.0
        ratios: List[float] = []
        clipped: List[float] = []
        grad_norm = 0.0

        for group in groups:
            cur = sequence_logprobs(
                model, tokenizer, group["seqs"], requires_grad=True
            )
            old_list: List[torch.Tensor] = group["old"]  # type: ignore[assignment]
            advs: List[float] = group["advs"]  # type: ignore[assignment]

            losses: List[torch.Tensor] = []
            for lp, old_lp, adv in zip(cur, old_list, advs):
                log_ratio = (lp - old_lp).mean()  # sequence-level: mean over tokens
                s = torch.exp(log_ratio)
                s_clipped = torch.clamp(s, 1.0 - args.eps_low, 1.0 + args.eps_high)
                loss_i = -torch.min(s * adv, s_clipped * adv)
                losses.append(loss_i)

                s_val = float(s.detach())
                ratios.append(s_val)
                outside = s_val < (1.0 - args.eps_low) or s_val > (1.0 + args.eps_high)
                clipped.append(1.0 if outside else 0.0)

            group_loss = torch.stack(losses).mean() / max(1, len(groups))
            group_loss.backward()
            step_loss += float(group_loss.detach())

        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
        )
        optimizer.step()

        mean_ratio = sum(ratios) / max(1, len(ratios))
        clip_frac = sum(clipped) / max(1, len(clipped))
        mean_reward = sum(all_rewards) / max(1, len(all_rewards))

        print(
            f"[GSPO] step={step}/{args.max_steps} "
            f"loss={step_loss:.6f} "
            f"mean_seq_ratio={mean_ratio:.6f} "
            f"clip_frac={clip_frac:.4f} "
            f"mean_reward={mean_reward:.4f} "
            f"grad_norm={grad_norm:.4f}",
            flush=True,
        )

        if args.verbose:
            for gi, group in enumerate(groups):
                print(
                    f"[GSPO]   group={gi} rewards={group['rewards']} "
                    f"texts={group['texts']}",
                    flush=True,
                )

    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        model.save_pretrained(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)
        print(f"[GSPO] Saved LoRA adapter to {args.output_dir}", flush=True)

    torch.cuda.empty_cache()
    print("[GSPO] Done", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GSPO (sequence-level GRPO) with LoRA")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--output_dir", type=str, default="")
    parser.add_argument("--max_steps", type=int, default=2)
    parser.add_argument("--num_prompts", type=int, default=4)
    parser.add_argument("--group_size", type=int, default=4)
    parser.add_argument("--max_new_tokens", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--eps_low", type=float, default=3e-4)
    parser.add_argument("--eps_high", type=float, default=4e-4)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("GSPO training requires CUDA (bf16, RTX 5070 Ti).")
    train(args)


if __name__ == "__main__":
    main()
