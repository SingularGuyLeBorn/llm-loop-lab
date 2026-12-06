#!/usr/bin/env python
"""Held-out terminal CE for LoopTitan released checkpoints (honest reproduction).

Loads a released HF checkpoint from NaturalScale through the release's own
`hf.py` (copied into a local package), computes next-token CE on a fixed slice
of held-out text, and optionally re-runs the same weights at a different
`num_visits` depth.

Usage:
  python eval_release.py --model-dir DIR --text FILE [--tokens 200000]
                         [--seq-len 2048] [--num-visits 2] [--device cuda]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import PreTrainedTokenizerFast


PKG_PARENT = Path(__file__).resolve().parent / "release_pkg"
sys.path.insert(0, str(PKG_PARENT))

from moeloop_release import MoeloopConfig, MoeloopForCausalLM  # noqa: E402


def load_text(path: Path, limit_chars: int | None = None) -> str:
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        table = pq.read_table(path)
        parts = [str(row) for row in table.column("text").to_pylist()]
        text = "\n".join(parts)
    else:
        text = path.read_text(encoding="utf-8", errors="replace")
    return text if limit_chars is None else text[:limit_chars]


def build_model(model_dir: Path, device: str, dtype: torch.dtype):
    cfg = MoeloopConfig.from_pretrained(str(model_dir))
    with torch.device("meta"):
        model = MoeloopForCausalLM(cfg)
    weights = load_file(str(model_dir / "model.safetensors"))
    missing, unexpected = model.load_state_dict(weights, strict=False, assign=True)
    del weights
    hard_missing = [k for k in missing if "rotary" not in k and "freqs" not in k]
    if hard_missing:
        raise RuntimeError(f"missing weights: {hard_missing[:5]} ({len(hard_missing)})")
    if unexpected:
        raise RuntimeError(f"unexpected weights: {unexpected[:5]} ({len(unexpected)})")
    model = model.to(device=device, dtype=dtype).eval()
    return cfg, model


@torch.no_grad()
def evaluate(model, tokenizer, text: str, *, seq_len: int, max_tokens: int,
             device: str, num_visits: int | None) -> dict:
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids
    ids = ids[:, :max_tokens]
    usable = (ids.size(1) // seq_len) * seq_len
    if usable < seq_len:
        raise ValueError("not enough tokens for one sequence")
    ids = ids[:, :usable].to(device)
    ce_sum = 0.0
    n_tokens = 0
    n_chunks = usable // seq_len
    for i in range(n_chunks):
        chunk = ids[:, i * seq_len:(i + 1) * seq_len]
        kwargs = {"labels": chunk}
        if num_visits is not None:
            kwargs["num_visits"] = num_visits
        out = model(chunk, **kwargs)
        # HF loss is mean over (seq_len-1) next-token targets.
        count = chunk.size(1) - 1
        ce_sum += float(out.loss) * count
        n_tokens += count
    ce = ce_sum / n_tokens
    return {
        "tokens": n_tokens,
        "chunks": n_chunks,
        "seq_len": seq_len,
        "num_visits": num_visits,
        "ce": ce,
        "perplexity": math.exp(min(ce, 50)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, type=Path)
    ap.add_argument("--text", required=True, type=Path)
    ap.add_argument("--tokens", type=int, default=200_000)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--num-visits", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()

    dtype = torch.bfloat16 if args.device.startswith("cuda") else torch.float32
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=str(args.model_dir / "tokenizer.json"),
        eos_token="<|im_end|>", pad_token="<|endoftext|>",
    )
    cfg, model = build_model(args.model_dir, args.device, dtype)
    text = load_text(args.text)
    result = evaluate(model, tokenizer, text, seq_len=args.seq_len,
                      max_tokens=args.tokens, device=args.device,
                      num_visits=args.num_visits)
    result.update({
        "model_dir": str(args.model_dir),
        "core": {"num_cells": cfg.model_config["num_cells"],
                 "num_visits": cfg.model_config["num_visits"],
                 "prefix_cells": cfg.model_config["prefix_cells"],
                 "suffix_cells": cfg.model_config["suffix_cells"],
                 "num_experts": cfg.model_config["num_experts"],
                 "top_k": cfg.model_config["top_k"]},
        "declared_test_bpb": None,
        "device": args.device,
        "dtype": str(dtype),
    })
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
