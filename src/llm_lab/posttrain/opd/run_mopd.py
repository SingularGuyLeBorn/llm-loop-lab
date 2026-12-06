#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_mopd.py -- Multi-teacher On-Policy Distillation (MOPD).

Two algorithms, selected by --algo:

  pg   (policy-gradient form)
       Student rolls out on a prompt. For each response token y_t:
           A_t  = clamp(log p_teacher(y_t) - log p_student_old(y_t), -max, +max)
           loss = -mean_t A_t * log p_student_new(y_t)
       A_t is stop-grad'ed. The teacher is a frozen domain PEFT adapter on the
       same base model (eval mode, adapters frozen).

  topk (top-K reverse KL with bias correction)
       For each position take the teacher's top-K tokens. With p_s, p_t the
       full-vocabulary softmax probabilities:
           loss = mean_pos sum_{v in topK} [ p_s(v) log(p_s(v)/p_t(v))
                                             - p_s(v) + p_t(v) ]
       The -p_s + p_t term makes the minimum sit at p_s == p_t on the top-K
       support. Full teacher logits are computed on the rollout sequence.
       K defaults to 8.

Teachers are routed by domain label ("math" / "code"). A missing adapter path
falls back to the frozen base model for that domain.

Environment: Python 3.10, torch 2.11, transformers 4.57.6, peft 0.21.3,
Windows, single 16GB GPU. No torchrl / unsloth.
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
import gc
import os
import random
import re
import sys
from contextlib import contextmanager

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from peft import LoraConfig, get_peft_model
except Exception as exc:  # pragma: no cover
    print(f"[MOPD] FATAL: peft is required ({exc})", file=sys.stderr)
    raise


# ---------------------------------------------------------------------------
# utilities
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_core_depth(config, default: int = 0) -> int:
    """Layer count; fall back to core_depth when num_hidden_layers is absent."""
    if config is None:
        return default
    for attr in ("num_hidden_layers", "core_depth", "n_layer", "num_layers",
                 "depth", "num_blocks"):
        value = getattr(config, attr, None)
        if isinstance(value, int) and value > 0:
            return value
    return default


def pick_device(requested):
    if requested:
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def pick_dtype(device: str):
    if str(device).startswith("cuda") and torch.cuda.is_available():
        if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.float32


def load_tokenizer(path: str):
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    if tok.pad_token_id is None:
        if tok.eos_token_id is not None:
            tok.pad_token = tok.eos_token
        elif tok.unk_token_id is not None:
            tok.pad_token = tok.unk_token
        else:
            tok.pad_token_id = 0
    return tok


def load_base_model(path: str, dtype, device: str):
    model = AutoModelForCausalLM.from_pretrained(
        path, trust_remote_code=True, torch_dtype=dtype,
    )
    model.to(device)
    model.eval()
    return model


def infer_target_modules(model):
    preferred = {
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
        "c_attn", "c_proj", "c_fc",
        "query_key_value", "dense", "Wqkv", "out_proj",
    }
    found = set()
    for name, module in model.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if leaf in preferred and isinstance(module, torch.nn.Linear):
            found.add(leaf)
    return sorted(found) if found else "all-linear"


# ---------------------------------------------------------------------------
# adapters
# ---------------------------------------------------------------------------

def load_teacher_adapters(model, teacher_paths: dict):
    """Load frozen domain adapters on the same base model.

    Returns domain -> adapter name ("math"/"code") or "base".
    """
    available = {}
    for domain, path in teacher_paths.items():
        if not path:
            print(f"[MOPD] no teacher path for '{domain}'; using frozen base model")
            available[domain] = "base"
            continue
        if not os.path.exists(path):
            print(f"[MOPD] teacher path for '{domain}' not found: {path}; "
                  f"using frozen base model")
            available[domain] = "base"
            continue
        try:
            model.load_adapter(path, adapter_name=domain, is_trainable=False)
            available[domain] = domain
            print(f"[MOPD] loaded frozen teacher adapter '{domain}' from {path}")
        except Exception as exc:
            print(f"[MOPD] WARNING: could not load teacher '{domain}' from "
                  f"{path}: {exc}")
            print(f"[MOPD] falling back to frozen base model for '{domain}'")
            available[domain] = "base"
    model.set_adapter("student")
    return available


def freeze_except_student(model) -> None:
    for name, param in model.named_parameters():
        param.requires_grad_(".student." in name)


@contextmanager
def teacher_context(model, adapter_name: str):
    """Temporarily activate a teacher adapter (or the bare base model)."""
    try:
        if adapter_name is None or adapter_name == "base":
            with model.disable_adapter():
                yield
        else:
            model.set_adapter(adapter_name)
            yield
    finally:
        model.set_adapter("student")


def forward_logits(model, input_ids, attention_mask):
    try:
        out = model(input_ids=input_ids, attention_mask=attention_mask,
                    use_cache=False)
    except TypeError:
        out = model(input_ids=input_ids, attention_mask=attention_mask)
    return out.logits


# ---------------------------------------------------------------------------
# losses
# ---------------------------------------------------------------------------

def token_logprobs(logits, labels):
    logits = logits.float()
    log_z = torch.logsumexp(logits, dim=-1)
    return logits.gather(-1, labels.unsqueeze(-1)).squeeze(-1) - log_z


def pg_loss_for_sequence(model, input_ids, attention_mask, prompt_len,
                         labels, teacher_name, max_adv):
    """Policy-gradient MOPD loss for one rollout sequence."""
    seq_len = input_ids.shape[1]
    lo, hi = prompt_len - 1, seq_len - 1

    with torch.no_grad():
        with teacher_context(model, teacher_name):
            teacher_logits = forward_logits(model, input_ids, attention_mask)
        teacher_tok = token_logprobs(teacher_logits[0, lo:hi, :], labels)

    # Student before the update (the rollout policy).
    model.set_adapter("student")
    with torch.no_grad():
        old_logits = forward_logits(model, input_ids, attention_mask)
        old_tok = token_logprobs(old_logits[0, lo:hi, :], labels)

    # Student after the update (differentiable).
    new_logits = forward_logits(model, input_ids, attention_mask)
    new_tok = token_logprobs(new_logits[0, lo:hi, :], labels)

    advantage = torch.clamp(teacher_tok - old_tok, -max_adv, max_adv).detach()
    return -(advantage * new_tok).mean()


def topk_loss_for_sequence(model, input_ids, attention_mask, prompt_len,
                           labels, teacher_name, k):
    """Bias-corrected top-K reverse-KL loss for one rollout sequence."""
    seq_len = input_ids.shape[1]
    lo, hi = prompt_len - 1, seq_len - 1

    # Full teacher logits on the rollout sequence.
    with torch.no_grad():
        with teacher_context(model, teacher_name):
            teacher_logits = forward_logits(model, input_ids, attention_mask)
        teacher_resp = teacher_logits[0, lo:hi, :].float()
        k = max(1, min(int(k), teacher_resp.shape[-1]))
        teacher_log_z = torch.logsumexp(teacher_resp, dim=-1, keepdim=True)
        teacher_topv, teacher_topi = torch.topk(teacher_resp, k, dim=-1)
        teacher_logp_k = (teacher_topv - teacher_log_z).detach()
        teacher_p_k = teacher_logp_k.exp()

    model.set_adapter("student")
    student_logits = forward_logits(model, input_ids, attention_mask)
    student_resp = student_logits[0, lo:hi, :].float()
    student_log_z = torch.logsumexp(student_resp, dim=-1, keepdim=True)
    student_topv = student_resp.gather(-1, teacher_topi)
    student_logp_k = student_topv - student_log_z
    student_p_k = student_logp_k.exp()

    per_position = (
        student_p_k * (student_logp_k - teacher_logp_k)
        - student_p_k
        + teacher_p_k
    ).sum(dim=-1)
    return per_position.mean()


# ---------------------------------------------------------------------------
# rollout + logging reward
# ---------------------------------------------------------------------------

def generate_response(model, tokenizer, prompt, max_new_tokens, temperature,
                      top_p, device):
    model.set_adapter("student")
    model.eval()
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc.get("attention_mask", torch.ones_like(input_ids)).to(device)
    with torch.no_grad():
        out = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    return out[0].tolist(), int(input_ids.shape[1])


def rule_reward(text: str, domain: str) -> float:
    """Cheap rule-based reward, used for logging only (never in the loss)."""
    t = (text or "").strip()
    if not t:
        return 0.0
    if domain == "math":
        if re.search(r"\\boxed\{[^{}]+\}", t):
            return 1.0
        if re.search(r"-?\d+(?:\.\d+)?", t):
            return 0.5
        return 0.0
    if "```" in t or re.search(r"\bdef\s+\w+\s*\(", t):
        return 1.0
    if re.search(r"\breturn\b", t):
        return 0.5
    return 0.0


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------

def run(args) -> None:
    set_seed(args.seed)
    device = pick_device(args.device)
    dtype = pick_dtype(device)
    print("[MOPD] algorithms: pg (policy-gradient), "
          "topk (top-K reverse-KL with bias correction)")
    print(f"[MOPD] algo={args.algo} device={device} dtype={dtype}")

    tokenizer = load_tokenizer(args.model)
    base = load_base_model(args.model, dtype, device)
    # transformers' generation cache needs num_hidden_layers; Recurloop only
    # declares core_depth.
    if not hasattr(base.config, "num_hidden_layers"):
        base.config.num_hidden_layers = get_core_depth(base.config, 8)
    if hasattr(base, "generation_config") and not hasattr(base.generation_config, "num_hidden_layers"):
        base.generation_config.num_hidden_layers = base.config.num_hidden_layers
    print(f"[MOPD] base_model={args.model} "
          f"core_depth={get_core_depth(getattr(base, 'config', None))}")

    target_modules = args.target_modules if args.target_modules else infer_target_modules(base)
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    try:
        model = get_peft_model(base, lora_config, adapter_name="student",
                               autocast_adapter_dtype=False)
    except TypeError:
        model = get_peft_model(base, lora_config, adapter_name="student")
    model.to(device)
    freeze_except_student(model)
    model.set_adapter("student")
    model.eval()
    print(f"[MOPD] student LoRA r={args.lora_r} alpha={args.lora_alpha} "
          f"dtype={dtype} targets={target_modules}")

    teacher_map = load_teacher_adapters(
        model,
        {"math": args.teacher_math, "code": args.teacher_code},
    )
    print(f"[MOPD] teacher_map={teacher_map}")

    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("No trainable student parameters found.")
    print(f"[MOPD] trainable_params={sum(p.numel() for p in trainable)}")
    optimizer = torch.optim.AdamW(trainable, lr=args.lr)

    prompts = [
        ("math", "What is 13 + 29? Give the final answer.\nAnswer:"),
        ("math", "Compute 7 * 8. Give the final answer.\nAnswer:"),
        ("code", "Write a Python function `add(a, b)` that returns the sum.\n"
                 "```python\n"),
        ("code", "Write a Python function `reverse(s)` that returns the reversed "
                 "string.\n```python\n"),
    ]

    accepted_steps = 0
    loss_history = []

    for step in range(1, args.max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        sequence_losses = []
        rewards = []

        for domain, prompt in prompts:
            teacher_name = teacher_map.get(domain, "base")
            for _ in range(args.group_size):
                seq, prompt_len = generate_response(
                    model, tokenizer, prompt,
                    args.max_new_tokens, args.temperature, args.top_p, device,
                )
                if len(seq) <= prompt_len:
                    continue

                response_ids = seq[prompt_len:]
                response_text = tokenizer.decode(response_ids,
                                                 skip_special_tokens=True)
                rewards.append(rule_reward(response_text, domain))

                input_ids = torch.tensor([seq], dtype=torch.long, device=device)
                attention_mask = torch.ones_like(input_ids)
                labels = torch.tensor(response_ids, dtype=torch.long, device=device)

                try:
                    if args.algo == "pg":
                        loss = pg_loss_for_sequence(
                            model, input_ids, attention_mask, prompt_len,
                            labels, teacher_name, args.max_adv,
                        )
                    else:
                        loss = topk_loss_for_sequence(
                            model, input_ids, attention_mask, prompt_len,
                            labels, teacher_name, args.topk,
                        )
                except Exception as exc:
                    print(f"[MOPD] WARNING: sequence loss failed: {exc}")
                    model.set_adapter("student")
                    continue

                if not torch.isfinite(loss):
                    print("[MOPD] WARNING: non-finite sequence loss; skipping")
                    model.set_adapter("student")
                    continue

                loss.backward()
                sequence_losses.append(float(loss.detach().cpu()))

        if not sequence_losses:
            print(f"[MOPD] algo={args.algo} step={step}/{args.max_steps} "
                  f"loss=nan accepted_steps={accepted_steps} "
                  f"(no valid sequences)")
            continue

        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
        grad_norm_value = (float(grad_norm.detach().cpu())
                           if torch.is_tensor(grad_norm) else float(grad_norm))
        if not torch.isfinite(grad_norm):
            print(f"[MOPD] algo={args.algo} step={step}/{args.max_steps} "
                  f"loss=nan grad_norm=nan accepted_steps={accepted_steps} "
                  f"(rejected)")
            optimizer.zero_grad(set_to_none=True)
            continue

        optimizer.step()
        accepted_steps += 1
        mean_loss = sum(sequence_losses) / len(sequence_losses)
        loss_history.append(mean_loss)
        mean_reward = sum(rewards) / len(rewards) if rewards else 0.0
        print(f"[MOPD] algo={args.algo} step={step}/{args.max_steps} "
              f"loss={mean_loss:.6f} reward={mean_reward:.3f} "
              f"grad_norm={grad_norm_value:.4f} accepted_steps={accepted_steps}")

    avg_loss = sum(loss_history) / len(loss_history) if loss_history else float("nan")
    print(f"[MOPD] algo={args.algo} Done. "
          f"accepted_steps={accepted_steps}/{args.max_steps} "
          f"avg_loss={avg_loss:.6f}")

    # Persist the trained student adapter (output_dir is required by the CLI).
    try:
        os.makedirs(args.output_dir, exist_ok=True)
        model.save_pretrained(args.output_dir, selected_adapters=["student"])
        tokenizer.save_pretrained(args.output_dir)
        print(f"[MOPD] saved student adapter to {args.output_dir}")
    except Exception as exc:
        print(f"[MOPD] WARNING: could not save adapter to {args.output_dir}: {exc}")

    del optimizer
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="MOPD demo: pg or topk multi-teacher on-policy distillation")
    p.add_argument("--algo", choices=["pg", "topk"], default="pg",
                   help="pg = policy-gradient form; topk = top-K reverse KL")
    p.add_argument("--model", required=True,
                   help="Base model path or HF id (trust_remote_code=True)")
    p.add_argument("--max_steps", type=int, default=2,
                   help="Number of optimizer steps (default 2)")
    p.add_argument("--teacher-math", default=None,
                   help="PEFT adapter path for the math domain teacher")
    p.add_argument("--teacher-code", default=None,
                   help="PEFT adapter path for the code domain teacher")
    p.add_argument("--output_dir", default=str(ROOT / "runs" / "legacy_2026-12-05" / "opd" / "recurloop_mopd" / "adapter_default"),
                   help="Directory to save the trained student adapter")
    p.add_argument("--max-new-tokens", type=int, default=16)
    p.add_argument("--G", "--group-size", dest="group_size", type=int, default=2,
                   help="Student rollouts per prompt (default 2)")
    p.add_argument("--topk", type=int, default=8,
                   help="K for the topk algorithm (default 8)")
    p.add_argument("--max-adv", type=float, default=5.0,
                   help="Clamp bound for the pg advantage")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lora-r", type=int, default=8)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--target-modules", default=None,
                   help="Comma-separated LoRA targets; auto-detected if omitted")
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None,
                   help="cuda / cpu; auto-detected if omitted")
    args = p.parse_args()
    if args.target_modules:
        args.target_modules = [m.strip() for m in args.target_modules.split(",")
                               if m.strip()]
    return args


def main():
    args = parse_args()
    try:
        run(args)
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
