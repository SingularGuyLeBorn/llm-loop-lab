"""Interleave stage-3 (GSM8K-style) and stage-4 (MATH500-skill) CoT rows.

Round-robin keeps the local mix near 50/50, which matters because SFT only
takes 60 optimizer steps (480 samples).  Code rows are dropped: their text does
not end with "The answer is X", and the current target benches are GSM8K /
MATH500.

Usage:
  python make_stage34_mix.py --out generated/gen_stage34_cot.jsonl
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
import os


def load(path: str):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage3", default=str(ROOT / "data" / "synthesis" / "generated" / "gen_stage3_cot.jsonl"))
    ap.add_argument("--stage4", default=str(ROOT / "data" / "synthesis" / "generated" / "gen_stage4_cot.jsonl"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    s3 = load(a.stage3)
    s4 = [r for r in load(a.stage4) if r.get("type") != "code_stage4"]
    out = []
    for i in range(max(len(s3), len(s4))):
        if i < len(s3):
            out.append(s3[i])
        if i < len(s4):
            out.append(s4[i])
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for rec in out:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[stage34] wrote {len(out)} rows (stage3={len(s3)}, stage4_math={len(s4)}) to {a.out}")


if __name__ == "__main__":
    main()
