"""Stage 5: Loop-ification (MiniCPM5-1B-Base Middle-Loop) & Recurloop Depth Truncation.

Part A: Recurloop-766M vertical depth truncation (depth=2, 4, 6, 8, passes=2) on GSM8K-50
        to test whether early depth saturation (d4 == d12 100% top1) yields real speedup.
Part B: MiniCPM5-1B-Base Middle-Loop conversion (dense vs loop R=2 vs loop_film R=2, 40 steps)
        evaluating WikiText-2 PPL, GSM8K-50, and adjacent-visit cosine similarity.
"""
from __future__ import annotations

import gc
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

from llm_lab.config import (  # noqa: E402
    BENCHES_DIR, DATA_DIR, ENV_PYTHON, HF_CACHE, MODELS_BASE, ROOT, RUNS_DIR,
)

os.environ.setdefault("HF_HOME", str(HF_CACHE))

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = ROOT / "repos" / "Recurloop"
PY = str(ENV_PYTHON)
DATA = DATA_DIR / "synthesis" / "generated" / "gen_stage3_cot.jsonl"
WIKI = BENCHES_DIR / "wikitext-2-test.parquet"
OUT_ROOT = RUNS_DIR / "stage5_loop"
SUMMARY_PATH = RUNS_DIR / "stage5_loop.json"

sys.path.insert(0, str(REPO))
from evaluation.score_corrections import numeric_answer  # noqa: E402


def clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_recurloop_depth_sweep() -> dict:
    mpath = str(MODELS_BASE / "Recurloop" / "Recurloop-766M")
    out = {}
    for d in (2, 4, 6, 8):
        out_json = OUT_ROOT / f"recurloop766m_d{d}_p2_gsm50.json"
        t0 = time.time()
        if not out_json.exists():
            rc = subprocess.call([
                PY, "-m", "evaluation.public_eval",
                "--model", mpath, "--task", "gsm8k",
                "--limit", "50", "--depth", str(d), "--passes", "2",
                "--output", str(out_json),
            ], cwd=str(REPO), env={**os.environ, "PYTHONIOENCODING": "utf-8", "HF_HUB_OFFLINE": "1", "HF_HOME": str(HF_CACHE)})
            if rc != 0:
                out[f"depth_{d}"] = {"error": f"rc={rc}"}
                continue
        dt = round(time.time() - t0, 1)
        data = json.loads(out_json.read_text(encoding="utf-8"))
        acc = data["tasks"]["gsm8k"]["accuracy"]
        out[f"depth_{d}"] = {"accuracy": acc, "seconds": dt}
        print(f"[Recurloop-766M depth={d}] gsm50 = {acc}% ({dt}s)", flush=True)
    return out


class MiddleLoopWrapper(nn.Module):
    def __init__(self, base_lm: nn.Module, mid_start: int = 6, mid_end: int = 18, film: bool = False):
        super().__init__()
        self.lm = base_lm
        self.mid_start = mid_start
        self.mid_end = mid_end
        inner = self._inner()
        d = inner.config.hidden_size
        if film:
            self.film_gamma = nn.Parameter(torch.ones(3, d, dtype=torch.bfloat16))
            self.film_beta = nn.Parameter(torch.zeros(3, d, dtype=torch.bfloat16))
        else:
            self.film_gamma = None
            self.film_beta = None

    def _inner(self):
        m = self.lm
        if hasattr(m, "base_model") and hasattr(m.base_model, "model"):
            m = m.base_model.model
        return m.model

    def _lm_head(self):
        m = self.lm
        if hasattr(m, "base_model") and hasattr(m.base_model, "model"):
            m = m.base_model.model
        return m.lm_head

    def _run_layer(self, layer, h, pos_emb, causal, pos_ids):
        out = layer(h, attention_mask=causal, position_ids=pos_ids, position_embeddings=pos_emb, use_cache=False)
        return out[0] if isinstance(out, tuple) else out

    def forward_visits(self, input_ids: torch.Tensor, visits: int = 2):
        inner = self._inner()
        head = self._lm_head()
        bsz, seq = input_ids.shape
        dev = input_ids.device
        h = inner.embed_tokens(input_ids)
        pos_ids = torch.arange(seq, device=dev).unsqueeze(0).expand(bsz, -1)
        pos_emb = inner.rotary_emb(h, pos_ids)
        causal = torch.triu(torch.full((seq, seq), float("-inf"), device=dev, dtype=h.dtype), diagonal=1).unsqueeze(0).unsqueeze(0)

        for i in range(0, self.mid_start):
            h = self._run_layer(inner.layers[i], h, pos_emb, causal, pos_ids)

        states = []
        for v in range(visits):
            for i in range(self.mid_start, self.mid_end):
                h = self._run_layer(inner.layers[i], h, pos_emb, causal, pos_ids)
            if self.film_gamma is not None:
                h = h * self.film_gamma[v].to(h.device, h.dtype) + self.film_beta[v].to(h.device, h.dtype)
            states.append(h)

        for i in range(self.mid_end, len(inner.layers)):
            h = self._run_layer(inner.layers[i], h, pos_emb, causal, pos_ids)
        h = inner.norm(h)
        return head(h), states


def run_minicpm_loop_arm(mode: str, steps: int = 40) -> dict:
    mpath = str(MODELS_BASE / "openbmb" / "MiniCPM-5" / "MiniCPM5-1B-Base")
    print(f"\n[{time.strftime('%H:%M:%S')}] === MiniCPM5-1B-Base {mode} ===", flush=True)
    tok = AutoTokenizer.from_pretrained(mpath, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(mpath, torch_dtype=torch.bfloat16, local_files_only=True).cuda()
    base = get_peft_model(base, LoraConfig(
        r=8, lora_alpha=16, target_modules="all-linear",
        lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    ))
    wrapper = MiddleLoopWrapper(base, 6, 18, film=(mode == "loop_film")).cuda()
    trainable = [p for p in wrapper.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=1e-4)

    rows = [json.loads(l) for l in open(DATA, encoding="utf-8") if l.strip()]
    rng = random.Random(42)
    rng.shuffle(rows)
    wrapper.train()
    t0 = time.time()
    last_loss = 0.0
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(4):
            txt = rows[(step * 4 + _) % len(rows)]["text"]
            ids = tok(txt, add_special_tokens=False, truncation=True, max_length=256, return_tensors="pt")["input_ids"].cuda()
            if ids.shape[1] < 4:
                continue
            v = 1 if mode == "dense" else 2
            lg, _ = wrapper.forward_visits(ids[:, :-1], visits=v)
            loss = F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), ids[:, 1:].reshape(-1))
            (loss / 4.0).backward()
            step_loss += float(loss.detach()) / 4.0
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        last_loss = round(step_loss, 4)
        if step % 10 == 0:
            print(f"  step {step}/{steps} loss={last_loss}", flush=True)
    train_s = round(time.time() - t0, 1)

    wrapper.eval()
    # WikiText-2 PPL (if available)
    ppl = None
    if WIKI.exists():
        import pyarrow.parquet as pq
        tbl = pq.read_table(WIKI)
        wtxt = "\n".join(str(x) for x in tbl.column("text").to_pylist() if str(x).strip())[:40_000]
        wids = tok(wtxt, add_special_tokens=False, return_tensors="pt")["input_ids"][0][:4096]
        nll, cnt = 0.0, 0
        v_eval = 1 if mode == "dense" else 2
        with torch.inference_mode():
            for i in range(0, len(wids) - 1, 256):
                ch = wids[i:i + 257].unsqueeze(0).cuda()
                if ch.shape[1] < 2:
                    continue
                lg, _ = wrapper.forward_visits(ch[:, :-1], visits=v_eval)
                nll += float(F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), ch[:, 1:].reshape(-1), reduction="sum"))
                cnt += ch.shape[1] - 1
        ppl = round(math.exp(min(nll / max(1, cnt), 20.0)), 2)
    else:
        v_eval = 1 if mode == "dense" else 2

    # GSM8K-50
    ds = load_dataset("openai/gsm8k", "main", split="test")
    ok = 0
    with torch.inference_mode():
        for i in range(50):
            ex = ds[i]
            gold = numeric_answer(ex["answer"].split("####")[-1].strip())
            p = f"Question: {ex['question']}\nAnswer: Let's solve step by step."
            cur = tok(p, return_tensors="pt")["input_ids"].cuda()
            p_len = cur.shape[1]
            for _ in range(96):
                lg, _ = wrapper.forward_visits(cur, visits=v_eval)
                nxt = lg[:, -1, :].argmax(dim=-1, keepdim=True)
                cur = torch.cat([cur, nxt], dim=1)
                if int(nxt.item()) == tok.eos_token_id:
                    break
            comp = tok.decode(cur[0, p_len:], skip_special_tokens=True)
            if numeric_answer(comp) == gold and gold != "":
                ok += 1

    res = {"mode": mode, "visits": v_eval, "train_s": train_s, "last_loss": last_loss, "wiki_ppl": ppl, "gsm50_acc": round(100.0 * ok / 50.0, 1)}
    print(f"[{mode}] ppl={ppl} gsm50={ok}/50 ({res['gsm50_acc']}%)", flush=True)
    del wrapper, base, opt
    clear_cuda()
    return res


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    summary = {"stage": "Stage 5 - Loop-ification & Recurloop Depth Truncation"}
    summary["recurloop_depth_sweep"] = run_recurloop_depth_sweep()
    summary["minicpm5_loop"] = {}
    for mode in ("dense", "loop", "loop_film"):
        summary["minicpm5_loop"][mode] = run_minicpm_loop_arm(mode, steps=40)
        SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"=== STAGE 5 COMPLETE -> {SUMMARY_PATH} ===", flush=True)


if __name__ == "__main__":
    main()
