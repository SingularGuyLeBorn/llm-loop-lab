#!/usr/bin/env python
"""Summarize LoopTitan released checkpoints: architecture knobs + paper-style test BPB."""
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

import json
from pathlib import Path

ROOT = ROOT / "models"
OUT = ROOT / "runs" / "eval_results" / "looptitan_release_table.md"

ORDER = [
    "LoopTitan-MoE12-1.3B-A0.2B-Muon",
    "LoopTitan-MoE12-Revisit-1.3B-A0.3B-Muon",
    "LoopTitan-Looped-1.3B-A0.2B-Muon",
    "LoopTitan-Unrolled-1.3B-A0.2B-Muon",
]


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


rows = []
for name in ORDER:
    d = ROOT / f"NaturalScale--{name}"
    cfg = read_json(d / "config.json")
    ev = read_json(d / "eval-test.json")
    if cfg is None:
        continue
    core = cfg.get("model_config", {})
    rows.append({
        "model": name,
        "cells": core.get("num_cells"),
        "visits": core.get("num_visits"),
        "prefix": core.get("prefix_cells"),
        "suffix": core.get("suffix_cells"),
        "experts": core.get("num_experts"),
        "top_k": core.get("top_k"),
        "bpb": None if ev is None else ev.get("bpb"),
        "ce": None if ev is None else ev.get("ce"),
    })

lines = [
    "# LoopTitan released checkpoints — paper test split",
    "",
    "All numbers below come from each release's own `eval-test.json`",
    "(10,009,889 label tokens, seq_len 4096, Qwen3-30B-A3B tokenizer).",
    "",
    "| model | cells | visits | prefix/suffix | experts/top-k | test BPB | test CE |",
    "|---|---|---|---|---|---|---|",
]
for r in rows:
    bpb = "—" if r["bpb"] is None else format(r["bpb"], ".6f")
    ce = "—" if r["ce"] is None else format(r["ce"], ".4f")
    lines.append(
        f"| {r['model']} | {r['cells']} | {r['visits']} | {r['prefix']}/{r['suffix']} | "
        f"{r['experts']}/{r['top_k']} | {bpb} | {ce} |"
    )

by = {r["model"]: r for r in rows}
pairs = [
    ("LoopTitan-Looped-1.3B-A0.2B-Muon", "LoopTitan-Unrolled-1.3B-A0.2B-Muon",
     "parameter reuse (looped vs unrolled twin)"),
    ("LoopTitan-MoE12-Revisit-1.3B-A0.3B-Muon", "LoopTitan-MoE12-1.3B-A0.2B-Muon",
     "revisit arm vs plain MoE12 (different active budget)"),
]
lines += ["", "## Deltas", ""]
for a, b, label in pairs:
    if a in by and b in by and by[a]["bpb"] and by[b]["bpb"]:
        da, db = by[a]["bpb"], by[b]["bpb"]
        lines.append(
            f"- **{label}**: {a} BPB={da:.6f} vs {b} BPB={db:.6f} → "
            f"Δ={da - db:+.6f} BPB ({(da - db) / db * 100:+.3f}%)"
        )

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
