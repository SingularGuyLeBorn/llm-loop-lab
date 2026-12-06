#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Honest greedy TPS benchmark: model.generate vs train-free speculative drafts.

Methods: baseline, mtp, dflash, dspark.  Draft heads are random (seeded) and
never trained, so acceptance is expected to be near zero.  The speculative
loops use a portable full-sequence forward (no KV cache) while the baseline
uses generate()'s KV cache, so variants may legitimately be slower.

Usage:
    python bench_tps.py --model /path/to/model
    python bench_tps.py --model /path/to/model --tokens 128 --output table.txt
"""

from __future__ import annotations

import argparse
import time
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT = "Explain in simple terms why the sky is blue."
BLOCK = 4          # K for dflash / dspark
DRAFT_RANK = 128   # rank of the random low-rank draft heads
MARKOV_RANK = 16   # rank of the dspark Markov lookup
SEED = 1234
WARMUP = 10


def get_num_layers(cfg) -> Optional[int]:
    """num_hidden_layers, falling back to core_depth (then common aliases)."""
    for name in ("num_hidden_layers", "core_depth", "n_layer", "num_layers"):
        v = getattr(cfg, name, None)
        if isinstance(v, int) and v > 0:
            return v
    return None


def get_hidden_size(cfg, model) -> int:
    # Several custom remote-code models return a tuple and reject
    # output_hidden_states. Use the target's logits (vocab-dim) as the
    # conditioning vector for the train-free draft heads instead.
    emb = model.get_output_embeddings()
    if emb is not None and hasattr(emb, "weight"):
        return int(emb.weight.shape[0])
    v = getattr(cfg, "vocab_size", None)
    if isinstance(v, int) and v > 0:
        return v
    return len(model.get_input_embeddings().weight)


def get_vocab_size(cfg, model, tokenizer) -> int:
    emb = model.get_output_embeddings()
    if emb is not None and hasattr(emb, "weight"):
        return int(emb.weight.shape[0])
    v = getattr(cfg, "vocab_size", None)
    if isinstance(v, int) and v > 0:
        return v
    return len(tokenizer)


class LowRankLinear(nn.Module):
    """Bias-free linear map implemented as down @ up (composition stays linear)."""

    def __init__(self, in_dim: int, out_dim: int, rank: int, dtype: torch.dtype):
        super().__init__()
        rank = max(1, min(rank, in_dim, out_dim))
        self.down = nn.Linear(in_dim, rank, bias=False, dtype=dtype)
        self.up = nn.Linear(rank, out_dim, bias=False, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(x.to(self.down.weight.dtype)))


class BlockHead(nn.Module):
    def __init__(self, hidden: int, vocab: int, k: int, rank: int, dtype: torch.dtype):
        super().__init__()
        self.k, self.vocab = k, vocab
        self.linear = LowRankLinear(hidden, vocab * k, rank, dtype)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.linear(h).view(h.shape[0], self.k, self.vocab)


class MarkovBias(nn.Module):
    def __init__(self, vocab: int, rank: int, dtype: torch.dtype, scale: float = 0.1):
        super().__init__()
        self.lookup = nn.Embedding(vocab, rank, dtype=dtype)
        self.proj = nn.Linear(rank, vocab, bias=False, dtype=dtype)
        self.scale = scale

    def forward(self, prev_ids: torch.Tensor) -> torch.Tensor:
        return self.scale * self.proj(self.lookup(prev_ids))


@torch.no_grad()
def run_target(model, ids: torch.Tensor):
    out = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
    logits = out.logits if hasattr(out, "logits") else out[0]
    # Logits are used as the conditioning vector (see get_hidden_size).
    return logits, logits


@torch.no_grad()
def baseline_generate(model, tokenizer, ids, n: int):
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    return model.generate(
        input_ids=ids, attention_mask=torch.ones_like(ids),
        max_new_tokens=n, min_new_tokens=n, do_sample=False, num_beams=1,
        use_cache=True, pad_token_id=pad,
    )


@torch.no_grad()
def spec_mtp(model, head, ids, n: int):
    """One extra token per step; head predicts t+2 from h_t."""
    ids = ids.clone()
    start = ids.shape[1]
    logits, hidden = run_target(model, ids)
    accepted: List[int] = []
    while ids.shape[1] - start < n:
        y1 = logits[:, -1:, :].argmax(-1)              # target token t+1
        d = head(hidden[:, -1:, :]).argmax(-1)         # draft token t+2
        ids2 = torch.cat([ids, y1], dim=1)
        logits2, hidden2 = run_target(model, ids2)
        t2 = logits2[:, -1:, :].argmax(-1)             # target token t+2
        if int(d[0, 0]) == int(t2[0, 0]):
            accepted.append(1)
            ids = torch.cat([ids2, d], dim=1)
        else:
            accepted.append(0)
            ids, logits, hidden = ids2, logits2, hidden2
        if ids.shape[1] - start > n:
            ids = ids[:, : start + n]
        if ids.shape[1] - start >= n:
            break
        if accepted[-1]:
            logits, hidden = run_target(model, ids)
    return ids, accepted


@torch.no_grad()
def spec_block(model, head, markov, ids, n: int, use_markov: bool):
    """K future tokens in one head pass; verify sequentially, accept longest prefix."""
    ids = ids.clone()
    start = ids.shape[1]
    logits, hidden = run_target(model, ids)
    accepted: List[int] = []
    while ids.shape[1] - start < n:
        L = ids.shape[1]
        block = head(hidden[:, -1:, :])                # [1, K, V]
        if use_markov:
            block = block + markov(ids[:, -1:])        # [1, 1, V] broadcast
        draft = block.argmax(-1)                       # [1, K]
        logits2, _ = run_target(model, torch.cat([ids, draft], dim=1))
        preds = logits2[:, L - 1:L - 1 + BLOCK, :].argmax(-1)  # [1, K]
        m = 0
        for i in range(BLOCK):
            if int(preds[0, i]) == int(draft[0, i]):
                m += 1
            else:
                break
        accepted.append(m)
        bonus = logits2[:, L - 1 + m:L + m, :].argmax(-1)      # [1, 1]
        ids = torch.cat([ids, draft[:, :m], bonus], dim=1)
        if ids.shape[1] - start > n:
            ids = ids[:, : start + n]
        if ids.shape[1] - start >= n:
            break
        logits, hidden = run_target(model, ids)
    return ids, accepted


def timed(fn, use_cuda: bool):
    if use_cuda:
        torch.cuda.synchronize()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        result = fn()
        e.record()
        torch.cuda.synchronize()
        return result, s.elapsed_time(e) / 1000.0
    t0 = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - t0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Greedy TPS benchmark with speculative drafts.")
    p.add_argument("--model", required=True, help="Local model path or HF hub id.")
    p.add_argument("--tokens", type=int, default=128, help="New tokens to generate.")
    p.add_argument("--output", default=None, help="Optional path to save the table.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    dtype = torch.bfloat16 if use_cuda else torch.float32
    if not use_cuda:
        print("[warn] CUDA unavailable; running CPU/float32 (TPS not representative).")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = 0

    print(f"[info] loading {args.model!r} dtype={dtype}")
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=dtype, trust_remote_code=True)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=dtype, trust_remote_code=True)
    model.to(device).eval()
    model.config.use_cache = True

    cfg = model.config
    n_layers = get_num_layers(cfg)
    hidden = get_hidden_size(cfg, model)
    vocab = get_vocab_size(cfg, model, tokenizer)
    print(f"[info] layers={n_layers} (num_hidden_layers/core_depth) "
          f"hidden={hidden} vocab={vocab} device={device}")

    ids = tokenizer(PROMPT, return_tensors="pt").input_ids.to(device)
    prompt_len = int(ids.shape[1])
    print(f"[info] prompt tokens={prompt_len} max_new_tokens={args.tokens}")

    mtp_head = LowRankLinear(hidden, vocab, DRAFT_RANK, dtype).to(device)
    block_head = BlockHead(hidden, vocab, BLOCK, DRAFT_RANK, dtype).to(device)
    markov = MarkovBias(vocab, MARKOV_RANK, dtype).to(device)

    # Untimed warm-up (10 tokens per method, as requested).
    baseline_generate(model, tokenizer, ids, WARMUP)
    spec_mtp(model, mtp_head, ids, WARMUP)
    spec_block(model, block_head, markov, ids, WARMUP, False)
    spec_block(model, block_head, markov, ids, WARMUP, True)
    if use_cuda:
        torch.cuda.synchronize()

    rows: List[Tuple[str, int, float, float, float]] = []

    def record(name: str, result, seconds: float, speculative: bool) -> None:
        if speculative:
            out_ids, accepted = result
            acc_len = sum(a + 1 for a in accepted) / len(accepted) if accepted else float("nan")
        else:
            out_ids = result
            acc_len = 1.0  # every generated token is "accepted" by definition
        tokens = int(out_ids.shape[1]) - prompt_len
        tps = tokens / seconds if seconds > 0 else float("nan")
        rows.append((name, tokens, seconds, tps, acc_len))
        if tokens != args.tokens:
            print(f"[warn] {name} produced {tokens} tokens, expected {args.tokens}")

    print("[run] baseline ...")
    res, sec = timed(lambda: baseline_generate(model, tokenizer, ids, args.tokens), use_cuda)
    record("baseline", res, sec, False)

    print("[run] mtp ...")
    res, sec = timed(lambda: spec_mtp(model, mtp_head, ids, args.tokens), use_cuda)
    record("mtp", res, sec, True)

    print("[run] dflash ...")
    res, sec = timed(lambda: spec_block(model, block_head, markov, ids, args.tokens, False), use_cuda)
    record("dflash", res, sec, True)

    print("[run] dspark ...")
    res, sec = timed(lambda: spec_block(model, block_head, markov, ids, args.tokens, True), use_cuda)
    record("dspark", res, sec, True)

    lines = []
    lines.append("=" * 62)
    lines.append(f"{'method':<10}{'tokens':>8}{'seconds':>11}{'TPS':>11}{'accepted_len':>14}")
    lines.append("-" * 62)
    for name, tokens, seconds, tps, acc_len in rows:
        acc = f"{acc_len:>14.3f}" if acc_len == acc_len else f"{'n/a':>14}"
        lines.append(f"{name:<10}{tokens:>8d}{seconds:>11.3f}{tps:>11.2f}{acc}")
    lines.append("=" * 62)
    lines.append("")
    lines.append("accepted_len = mean tokens emitted per target verification step")
    lines.append("(baseline 1.0; mtp max 2; dflash/dspark max K+1).")
    lines.append("baseline uses generate()'s KV cache; variants use a full-sequence")
    lines.append("forward without KV cache, so a variant may honestly be slower.")
    lines.append("Draft heads are random and untrained; near-zero acceptance is expected.")

    table = "\n".join(lines)
    print()
    print(table)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            fh.write(table + "\n")
        print(f"\n[info] table written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
