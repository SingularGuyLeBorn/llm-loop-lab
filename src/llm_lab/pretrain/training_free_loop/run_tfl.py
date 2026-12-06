"""Training-free looped transformer: exploration on a frozen small checkpoint.

Implements the damped-Euler / RK loop wrapper of Chen et al. (arXiv:2605.23872)
on a stock HF Llama-style checkpoint (no training, no new parameters):

    g = L_b o ... o L_a                       (contiguous mid-stack window)
    x_{k+1} = x_k + (1/K) * (g(x_k) - x_k)    (damped Euler, K substeps)
    x_1 = beta * g(x_0) + (1-beta) * x_K      (anchor blend, beta in [0,1])

Evaluated on the *official* public_eval multiple-choice cases (same 25-shot ARC
prompts, same acc_norm rule), so numbers are directly comparable.

Usage
-----
  python run_tfl.py --model ... --tasks arc_challenge --limit 200
  python run_tfl.py --model ... --tasks arc_challenge,hellaswag --configs base,n4_K2_b50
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
import sys
import time

import torch
import torch.nn as nn

REPO = str(ROOT / "repos" / "Recurloop")
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class LoopBlock(nn.Module):
    """Runs a contiguous window of decoder layers with damped sub-steps."""

    def __init__(self, layers, K: int, beta: float, naive: bool = False):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.attention_type = getattr(layers[0], "attention_type", "full_attention")
        self.K = int(K)
        self.beta = float(beta)
        self.naive = bool(naive)
        self.record: list[float] | None = None

    def _g(self, x, **kw):
        for layer in self.layers:
            out = layer(x, **kw)
            x = out[0] if isinstance(out, tuple) else out
        return x

    def forward(self, hidden_states, **kw):
        kw["use_cache"] = False
        kw.pop("past_key_values", None)

        x0 = hidden_states
        g0 = self._g(x0, **kw)

        if self.K <= 1 and self.beta >= 1.0:
            return g0

        if self.naive:
            # naive re-application: step size 1, no damping
            x = g0
            for _ in range(self.K - 1):
                x = self._g(x, **kw)
            return x

        x = x0
        for _ in range(self.K):
            y = self._g(x, **kw)
            x = x + (y - x) / self.K
        if self.record is not None:
            self.record.append(float((x - x0).norm() / (x0.norm() + 1e-8)))
            self.record.append(float(torch.nn.functional.cosine_similarity(
                x.flatten(), x0.flatten(), dim=0)))
        if self.beta > 0.0:
            x = self.beta * g0 + (1.0 - self.beta) * x
        return x


def build_looped(model, n: int, center: float, K: int, beta: float, naive: bool):
    """Replace the mid-stack window with one LoopBlock; returns a restore handle."""
    base = model.model
    if not hasattr(base, "_orig_layers"):
        base._orig_layers = list(base.layers)
    orig = base._orig_layers
    total = len(orig)
    start = int(round(center * (total - n)))
    start = max(0, min(start, total - n))
    window = orig[start:start + n]
    modules = nn.ModuleList(
        orig[:start] + [LoopBlock(window, K=K, beta=beta, naive=naive)] + orig[start + n:]
    )
    base.layers = modules
    base.config.num_hidden_layers = len(modules)
    return modules[start], (start, start + n - 1)


def restore(model) -> None:
    base = model.model
    if hasattr(base, "_orig_layers"):
        base.layers = nn.ModuleList(base._orig_layers)
        base.config.num_hidden_layers = len(base._orig_layers)


def load_tasks(tasks, limit):
    import bench_shim
    pe = bench_shim.install()
    out = {}
    for t in tasks:
        cases = [c for c in pe._load_cases(t) if c.get("mode") == "mc"]
        if limit:
            cases = cases[:limit]
        out[t] = cases
        log(f"task {t}: {len(cases)} mc cases")
    return out


@torch.no_grad()
def score_cases(model, tok, cases, max_len=2048):
    correct = 0
    for i, c in enumerate(cases):
        ranks = []
        for ctx, cont in c["pairs"]:
            trimmed = ctx.rstrip()
            answer = ctx[len(trimmed):] + cont
            prefix = tok(trimmed, add_special_tokens=False)["input_ids"]
            full = tok(trimmed + answer, add_special_tokens=False)["input_ids"]
            target = full[len(prefix):]
            if not prefix or not target:
                ranks.append(-1e9)
                continue
            ids = torch.tensor([full[-max_len:]], device=model.device)
            offset = len(full) - ids.shape[1]
            out = model(input_ids=ids, use_cache=False)
            start = len(prefix) - 1 - offset
            end = start + len(target)
            if start >= 0 and end <= out.logits.shape[1]:
                lp = torch.log_softmax(out.logits[0, start:end].float(), dim=-1)
            else:  # prefix got truncated (not expected on these benches)
                lp = torch.log_softmax(out.logits[0].float(), dim=-1)
                start = 0
            vals = []
            for j, t in enumerate(target):
                pos = len(prefix) - 1 + j - offset - start
                if 0 <= pos < lp.shape[0]:
                    vals.append(float(lp[pos, t]))
            s = sum(vals) if vals else -1e9
            if c.get("metric") == "acc_norm":
                s = s / max(len(cont.strip()), 1)
            ranks.append(s)
        pred = max(range(len(ranks)), key=ranks.__getitem__)
        correct += int(pred == c["gold"])
        if (i + 1) % 50 == 0:
            log(f"  {i+1}/{len(cases)} acc={correct/(i+1):.3f}")
    return 100.0 * correct / max(1, len(cases)), correct


DEFAULT_CONFIGS = {
    "base":       dict(n=0, center=0.0, K=1, beta=1.0, naive=False),
    "n4_K1_b100": dict(n=4, center=0.40, K=1, beta=1.0, naive=False),
    "n4_naive2":  dict(n=4, center=0.40, K=2, beta=0.0, naive=True),
    "n4_K2_b0":   dict(n=4, center=0.40, K=2, beta=0.0, naive=False),
    "n4_K2_b50":  dict(n=4, center=0.40, K=2, beta=0.5, naive=False),
    "n4_K3_b50":  dict(n=4, center=0.40, K=3, beta=0.5, naive=False),
    "n4_K4_b50":  dict(n=4, center=0.40, K=4, beta=0.5, naive=False),
    "n3_K3_b50":  dict(n=3, center=0.40, K=3, beta=0.5, naive=False),
    "n6_K3_b50":  dict(n=6, center=0.40, K=3, beta=0.5, naive=False),
    "n4_K3_b50_e": dict(n=4, center=0.25, K=3, beta=0.5, naive=False),
    "n4_K3_b50_l": dict(n=4, center=0.58, K=3, beta=0.5, naive=False),
}

# The mechanism test only needs: an identity check, the naive collapse
# control, damping strength, the n=6 cliff, and one window-position shift.
GROUPS = {
    "core": ["base", "n4_K1_b100", "n4_naive2", "n4_K2_b50",
             "n4_K3_b50", "n4_K4_b50", "n6_K3_b50", "n4_K3_b50_e"],
    "all": list(DEFAULT_CONFIGS),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "base" / "Qwen" / "Qwen2.5" / "Qwen2.5-1.5B"))
    ap.add_argument("--tasks", default="arc_challenge")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--configs", default="all")
    ap.add_argument("--out", default=str(ROOT / "src" / "llm_lab" / "pretrain" / "training_free_loop" / "results.json"))
    ap.add_argument("--trust_remote_code", action="store_true")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=a.trust_remote_code)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        a.model, trust_remote_code=a.trust_remote_code, dtype=torch.bfloat16,
    ).to(a.device).eval()
    model.config.use_cache = False
    n_layers = len(model.model.layers)
    log(f"model {a.model} layers={n_layers} dtype={next(model.parameters()).dtype}")

    tasks = [t.strip() for t in a.tasks.split(",") if t.strip()]
    data = load_tasks(tasks, a.limit)

    if a.configs in GROUPS:
        names = GROUPS[a.configs]
    else:
        names = [c.strip() for c in a.configs.split(",")]
    results = {"model": a.model, "limit": a.limit, "tasks": tasks, "runs": {}}

    for name in names:
        cfg = DEFAULT_CONFIGS[name]
        if cfg["n"] == 0:
            restore(model)
            window = None
        else:
            blk, window = build_looped(model, cfg["n"], cfg["center"], cfg["K"],
                                       cfg["beta"], cfg["naive"])
        t0 = time.time()
        run = {"config": cfg, "window": window, "tasks": {}}
        for t in tasks:
            acc, correct = score_cases(model, tok, data[t])
            run["tasks"][t] = {"acc": round(acc, 2), "correct": correct, "n": len(data[t])}
            log(f"{name:14s} {t:14s} acc={acc:.2f}% ({correct}/{len(data[t])}) "
                f"[{time.time()-t0:.0f}s]")
        if cfg["n"] > 0 and hasattr(blk, "record"):
            blk.record = []
            probe = tok(data[tasks[0]][0]["pairs"][0][0], return_tensors="pt",
                        truncation=True, max_length=1024).input_ids.to(model.device)
            with torch.no_grad():
                model(input_ids=probe, use_cache=False)
            run["drift"] = [round(v, 5) for v in blk.record]
            blk.record = None
        run["seconds"] = round(time.time() - t0, 1)
        results["runs"][name] = run
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        restore(model)

    log(f"saved {a.out}")


if __name__ == "__main__":
    main()




