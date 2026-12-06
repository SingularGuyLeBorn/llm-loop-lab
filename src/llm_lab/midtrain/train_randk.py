"""Loop post-training objective sweep for Recurloop.

Motivated by Zhou et al., "Learning to Compute Is Not Learning to Retain or
Reuse in Looped Transformers" (arXiv:2610.19768):

  * supervising only the final position teaches the model to compute but not
    to retain; a randomly chosen supervised position per example retains far
    better at loops beyond the training exit;
  * jittering the training exit (random number of loops) also improves
    longer-loop behaviour;
  * truncating gradients does not help.

This script adapts those objectives to a causal LM:

  --pos_mode all      standard next-token loss on every position (control)
  --pos_mode final    loss on the last --final_tokens positions (answer span)
  --pos_mode random   loss on --pos_samples random positions drawn from the
                      solution span (after the question), uniformly

`--kmin/--kmax` jitter the number of core iterations (loop depth) per
micro-batch; `--passes_min/--passes_max` jitter the time-axis passes.
Setting min=max gives the fixed-depth control.  Everything else (data,
rank, lr, steps, seed) is held fixed across arms so the comparison is
matched.

Usage
-----
  python train_randk.py --model models/base/Recurloop/Recurloop-766M \
    --data data/synthesis/generated/gen_stage3_cot.jsonl \
    --output_dir runs/legacy_2026-12-05/midtrain/loop_objective/all_fixed \
    --pos_mode all --kmin 8 --kmax 8 --max_steps 60

  python train_randk.py ... --pos_mode random --pos_samples 16 \
    --kmin 1 --kmax 8
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max_steps", type=int, default=60)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--max_length", type=int, default=320)
    ap.add_argument("--pos_mode", choices=["all", "final", "random"], default="all")
    ap.add_argument("--pos_samples", type=int, default=16,
                    help="number of supervised positions per example in random mode")
    ap.add_argument("--final_tokens", type=int, default=8,
                    help="number of trailing positions supervised in final mode")
    ap.add_argument("--kmin", type=int, default=8)
    ap.add_argument("--kmax", type=int, default=8)
    ap.add_argument("--passes_min", type=int, default=2)
    ap.add_argument("--passes_max", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--target", default="all-linear")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--limit_rows", type=int, default=0)
    return ap.parse_args()


def main() -> None:
    a = parse_args()

    random.seed(a.seed)
    torch.manual_seed(a.seed)

    rows = [json.loads(l) for l in open(a.data, encoding="utf-8") if l.strip()]
    if a.limit_rows:
        rows = rows[:a.limit_rows]
    log(f"{len(rows)} rows from {a.data}")

    dtype = torch.bfloat16 if a.dtype == "bf16" else torch.float32
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        a.model, trust_remote_code=True, torch_dtype=dtype,
    ).to(a.device)
    if not hasattr(model.config, "num_hidden_layers"):
        model.config.num_hidden_layers = getattr(model.config, "core_depth", 8)
    model = get_peft_model(model, LoraConfig(
        r=a.rank, lora_alpha=2 * a.rank, target_modules=a.target, lora_dropout=0.05,
        bias="none", task_type="CAUSAL_LM",
    ))
    model.print_trainable_parameters()
    model.train()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr)
    eos_id = tok.eos_token_id

    def encode(text: str) -> list[int]:
        return tok(text, add_special_tokens=False, truncation=True,
                   max_length=a.max_length)["input_ids"]

    def make_ids(row: dict) -> tuple[torch.Tensor, int]:
        text = row["text"]
        ids = encode(text)
        # Where the solution starts (question is copied verbatim in `text`).
        q_len = 0
        q = row.get("question")
        if q:
            idx = text.find(q)
            if idx >= 0:
                q_len = len(encode(text[:idx + len(q)]))
        return torch.tensor([ids], device=a.device), min(q_len, max(0, len(ids) - 2))

    def select_positions(ids: torch.Tensor, q_len: int) -> torch.Tensor:
        n = ids.shape[1]
        last = n - 2  # target index; predicts token last+1
        if last < 0:
            return torch.zeros(1, dtype=torch.long, device=ids.device)
        if a.pos_mode == "all":
            return torch.arange(0, last + 1, device=ids.device)
        if a.pos_mode == "final":
            k = max(1, min(a.final_tokens, last + 1))
            return torch.arange(last + 1 - k, last + 1, device=ids.device)
        # random: sample from the solution span, excluding the final EOS/period
        start = max(0, min(q_len, last))
        end = last + 1
        pool = list(range(start, end))
        if len(pool) < min(a.pos_samples, end):
            # Question longer than the truncated window (or short solution):
            # fall back to the full sequence so the arm still gets signal.
            pool = list(range(0, end))
        k = min(a.pos_samples, len(pool))
        return torch.tensor(sorted(random.sample(pool, k)), dtype=torch.long,
                            device=ids.device)

    order = list(range(len(rows)))
    random.shuffle(order)
    cursor = 0
    last_loss = None
    for step in range(1, a.max_steps + 1):
        opt.zero_grad(set_to_none=True)
        losses = []
        depths = []
        passes = []
        npos = []
        for _ in range(a.grad_accum):
            if cursor >= len(order):
                random.shuffle(order)
                cursor = 0
            row = rows[order[cursor]]
            cursor += 1
            ids, q_len = make_ids(row)
            k = random.randint(a.kmin, a.kmax)
            p = random.randint(a.passes_min, a.passes_max)
            depths.append(k)
            passes.append(p)

            out = model(input_ids=ids, depth=k, passes=p, use_cache=False)
            logits = out.logits[:, :-1, :].reshape(-1, out.logits.shape[-1]).float()
            labels = ids[:, 1:].reshape(-1)
            ce = F.cross_entropy(logits, labels, reduction="none")
            pos = select_positions(ids, q_len)
            npos.append(len(pos))
            loss = ce[pos].mean() / a.grad_accum
            loss.backward()
            losses.append(float(loss.detach()) * a.grad_accum)

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        last_loss = sum(losses) / len(losses)
        if step % 10 == 0 or step == 1:
            log(f"step {step}/{a.max_steps} loss={last_loss:.4f} "
                f"depth={depths} passes={passes} npos={npos}")

    os.makedirs(a.output_dir, exist_ok=True)
    model.save_pretrained(a.output_dir)
    with open(os.path.join(a.output_dir, "train_meta.json"), "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in vars(a).items()}, f, indent=2)
    log(f"adapter saved to {a.output_dir} (last loss={last_loss:.4f})")


if __name__ == "__main__":
    main()
