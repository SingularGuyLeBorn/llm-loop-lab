"""CPU unit test for the passes=1 ParallelKV.step fix.

Builds a tiny fake model, calls step() twice, and checks that `previous` stays
empty and the logits have the right shape.  Before the fix, the second step
failed because `h[:-1]` (empty) was split into one [0,1,d] chunk.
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

import sys

import torch
import torch.nn as nn

sys.path.insert(0, str(ROOT / "repos" / "Recurloop"))

from recurloop.reference import ParallelKV  # noqa: E402


class FakeBase(nn.Module):
    def __init__(self, d=8, vocab=11):
        super().__init__()
        self.freqs_cis = torch.zeros(1, 32, 2)
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward(self, x):
        return x


class FakeModel(nn.Module):
    def __init__(self, d=8, vocab=11):
        super().__init__()
        self.config = type("C", (), {"max_position_embeddings": 32})()
        self.base = FakeBase(d, vocab)
        self.emb = nn.Embedding(vocab, d)

    def get_input_embeddings(self):
        return self.emb

    def inject_feedback(self, e, last, boundary):
        return e


def main() -> None:
    torch.manual_seed(0)
    model = FakeModel()
    engine = ParallelKV(model, passes=1, depth=8)
    engine.capacity = 16
    engine.prefilling = False
    engine.position = 0
    engine.banks = [torch.zeros(1, 16, 8)]
    engine.previous = []
    engine.previous_token = torch.zeros(1, 1, dtype=torch.long)
    # bypass the real trunk/attention
    engine.run_trunk = lambda z, noise, freq: torch.zeros(1, 1, 8)

    for step in range(2):
        out = engine.step(torch.tensor([[2]]))
        assert out.shape == (1, 11), out.shape
        assert engine.previous == [], f"previous corrupted at step {step}: {engine.previous}"
        print(f"step {step}: logits {tuple(out.shape)}, previous_len={len(engine.previous)}")

    print("PASS: passes=1 decode path survives multiple steps")


if __name__ == "__main__":
    main()
