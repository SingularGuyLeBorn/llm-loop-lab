"""Stage 2: Unified Baseline Evaluation for the 4 Selected Core Models.

Models (2 families x 2 models):
  Family A (native dual-axis looped): Recurloop-400M, Recurloop-766M
  Family B (dense Llama-style):       MiniCPM5-1B-Base, MiniCPM5-1B

Evaluates with exact official public_eval prompts & grading rules:
  1. WikiText-2 test split: exact CE, token PPL, AND fair cross-tokenizer BPB (bits-per-byte).
  2. GSM8K-100 (8-shot Wei/OLMES CoT, numeric_answer + SymPy/loose false-negative audit).
     - For MiniCPM5, reports BOTH exact official stop ("\n\n" included) and paragraph-safe stop
       (stop only at "Question:" / EOS) so we catch any premature newline truncation!
     - For MiniCPM5-1B, also runs chat mode with enable_thinking=False.
  3. MATH500-100 (4-shot Minerva CoT, official MathJudge + SymPy/loose false-negative audit).
  4. Reuses already-verified Recurloop-766M GSM8K-100 (52/100) & MATH500-100 (36/100) official
     JSONs (plus a 15-item GSM8K speed/audit run) to avoid redundant GPU hours.

Outputs:
  - Per-task resumable JSON & per-item JSONL under E:\\llm-research\\runs\\stage2\\
  - Combined summary at E:\\llm-research\\runs\\eval_results\\stage2_baseline.json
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

import gc
import json
import math
import os
import re
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HOME"] = str(ROOT / "cache" / "huggingface")

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

# ROOT is defined by the bootstrap block above
REPO = ROOT / "repos" / "Recurloop"
OUT_DIR = ROOT / "runs" / "stage2"
SUMMARY_PATH = ROOT / "runs" / "eval_results" / "stage2_baseline.json"
WIKI_PATH = ROOT / "data" / "benches" / "wikitext-2-test.parquet"

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(ROOT / "src" / "llm_lab" / "eval" / "verifiers"))

from evaluation import public_eval as pe  # noqa: E402
from evaluation.math_judge import (  # noqa: E402
    MathJudge, last_boxed_only_string, normalize_final_answer, remove_boxed,
)
from evaluation.score_corrections import numeric_answer  # noqa: E402
from recurloop.reference import ParallelKV  # noqa: E402
from recurloop.runtime import complete as rl_complete, load_model as rl_load_model  # noqa: E402
import unified_verifier as uv  # noqa: E402


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def wilson_ci(k: int, n: int, z: float = 1.95996398454) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return [round(100.0 * (center - half), 1), round(100.0 * (center + half), 1)]


def load_wiki_text(max_chars: int = 120_000) -> str:
    import pyarrow.parquet as pq
    tbl = pq.read_table(WIKI_PATH)
    txt = "\n".join(str(x) for x in tbl.column("text").to_pylist() if str(x).strip())
    return txt[:max_chars]


def clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def loose_gsm_check(comp: str, gold: str) -> bool:
    """Checks if gold number appears in the final sentence or via SymPy verifier."""
    g_norm = numeric_answer(str(gold))
    if not g_norm:
        return False
    if numeric_answer(comp) == g_norm:
        return True
    # Check unified_verifier
    try:
        vr = uv.verify_math(comp, str(gold))
        if vr.ok:
            return True
    except Exception:
        pass
    # Last line / boxed check
    bx = last_boxed_only_string(comp)
    if bx and numeric_answer(remove_boxed(bx)) == g_norm:
        return True
    return False


def loose_math_check(comp: str, gold: str) -> bool:
    try:
        if uv.verify_math(comp, str(gold)).ok:
            return True
    except Exception:
        pass
    return False


class StopOnStrings(StoppingCriteria):
    def __init__(self, tok, prompt_len: int, stops: tuple[str, ...]):
        self.tok = tok
        self.prompt_len = prompt_len
        self.stops = stops
        self.hit_stop: str | None = None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        gen_ids = input_ids[0, self.prompt_len:].tolist()
        if not gen_ids:
            return False
        # Only decode tail (last 24 tokens cover any multi-token stop string)
        tail = self.tok.decode(gen_ids[-24:], skip_special_tokens=False)
        for s in self.stops:
            if s in tail:
                self.hit_stop = s
                return True
        return False


def truncate_at_stops(text: str, stops: tuple[str, ...]) -> tuple[str, str | None]:
    best_idx = len(text)
    best_s = None
    for s in stops:
        idx = text.find(s)
        if idx != -1 and idx < best_idx:
            best_idx = idx
            best_s = s
    return text[:best_idx], best_s


# --------------------------------------------------------------------------- #
# WikiText-2 PPL + fair cross-tokenizer BPB
# --------------------------------------------------------------------------- #
@torch.inference_mode()
def eval_wiki_bpb(name: str, model_dir: Path, family: str, text: str, max_bytes: int = 65536, seq_len: int = 512) -> dict:
    out_p = OUT_DIR / f"wiki_{name}.json"
    if out_p.exists():
        log(f"[wiki {name}] cached -> skip")
        return json.loads(out_p.read_text(encoding="utf-8"))

    # Exact identical UTF-8 text slice across ALL tokenizers for apples-to-apples BPB!
    raw_bytes = text.encode("utf-8")[:max_bytes]
    slice_text = raw_bytes.decode("utf-8", errors="ignore")
    n_bytes = len(slice_text.encode("utf-8"))

    trust_rc = (family == "recurloop")
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=trust_rc)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), dtype=torch.bfloat16, trust_remote_code=trust_rc
    ).cuda().eval()

    ids = tok(slice_text, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
    nll_sum = 0.0
    tok_cnt = 0
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    for i in range(0, len(ids) - 1, seq_len):
        chunk = ids[i:i + seq_len + 1].unsqueeze(0).cuda()
        if chunk.shape[1] < 2:
            continue
        if family == "recurloop":
            lg = model(input_ids=chunk[:, :-1], depth=8, passes=2, use_cache=False).logits.float()
        else:
            lg = model(input_ids=chunk[:, :-1], use_cache=False).logits.float()
        loss = F.cross_entropy(
            lg.reshape(-1, lg.shape[-1]), chunk[:, 1:].reshape(-1), reduction="sum"
        )
        nll_sum += float(loss)
        tok_cnt += int(chunk.shape[1] - 1)
    dt = round(time.time() - t0, 2)
    peak_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    ce_nats = nll_sum / max(1, tok_cnt)
    ppl = math.exp(min(ce_nats, 20.0))
    # Account for scored fraction of tokens -> effective scored bytes
    scored_bytes = n_bytes * (tok_cnt / max(1, len(ids)))
    bpb = (nll_sum / math.log(2.0)) / max(1.0, scored_bytes)

    res = {
        "model": name,
        "utf8_bytes": n_bytes,
        "total_tokens": int(len(ids)),
        "scored_tokens": tok_cnt,
        "bytes_per_token": round(n_bytes / max(1, len(ids)), 3),
        "ce_nats": round(ce_nats, 4),
        "token_ppl": round(ppl, 3),
        "bpb": round(bpb, 4),
        "seconds": dt,
        "peak_vram_mb": peak_mb,
    }
    out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"[wiki {name}] bpb={res['bpb']} ppl={res['token_ppl']} bytes/tok={res['bytes_per_token']} "
        f"({tok_cnt} toks, {dt}s, {peak_mb}MB)")
    del model
    clear_cuda()
    return res


# --------------------------------------------------------------------------- #
# Recurloop official ParallelKV evaluator (identical to public_eval.py)
# --------------------------------------------------------------------------- #
@torch.inference_mode()
def eval_recurloop_task(name: str, model_dir: Path, task: str, limit: int, tag_suffix: str = "") -> dict:
    tag = f"{name}_{task}{tag_suffix}"
    out_json = OUT_DIR / f"{tag}.json"
    out_jsonl = OUT_DIR / f"{tag}_items.jsonl"
    if out_json.exists():
        log(f"[{tag}] cached -> skip")
        return json.loads(out_json.read_text(encoding="utf-8"))

    cases = pe._load_cases(task)[:limit]
    model, tokenizer, meta = rl_load_model(str(model_dir), None)
    engine = ParallelKV(model, passes=2, depth=8)
    torch.cuda.reset_peak_memory_stats()

    correct = 0
    loose_ok = 0
    fn_candidates = []
    sample_errors = []
    tot_toks = 0
    hit_max = 0
    t0 = time.time()

    with open(out_jsonl, "w", encoding="utf-8") as jf:
        for idx, case in enumerate(cases):
            update_base = 1234 + idx
            ids = [0] + tokenizer.encode(case["prompt"], add_special_tokens=False).ids
            budget = min(case["max_new_tokens"], model.config.max_position_embeddings - len(ids))
            if budget < 1:
                ids = [0] + ids[-(model.config.max_position_embeddings - 65):]
                budget = 64
            ti = time.time()
            res = rl_complete(engine, tokenizer, ids, budget, update_base, case["stops"])
            comp = res["completion"]
            n_gen = len(tokenizer.encode(comp, add_special_tokens=False).ids)
            tot_toks += n_gen
            if n_gen >= budget - 2:
                hit_max += 1
            ok = bool(pe._grade_gen(case, comp, "export"))
            lok = ok or (loose_gsm_check(comp, case["gold"]) if task == "gsm8k" else loose_math_check(comp, case["gold"]))
            correct += int(ok)
            loose_ok += int(lok)
            pred_s = numeric_answer(comp) if task == "gsm8k" else (
                remove_boxed(last_boxed_only_string(comp)) if last_boxed_only_string(comp) else ""
            )
            row = {
                "idx": idx, "id": case["id"], "gold": str(case["gold"]),
                "pred": str(pred_s)[:80], "ok": ok, "loose_ok": lok,
                "gen_tokens": n_gen, "sec": round(time.time() - ti, 2),
                "completion": comp[:600],
            }
            jf.write(json.dumps(row, ensure_ascii=False) + "\n")
            if lok and not ok and len(fn_candidates) < 6:
                fn_candidates.append(row)
            elif not ok and len(sample_errors) < 3:
                sample_errors.append({k: row[k] for k in ("idx", "gold", "pred", "gen_tokens", "completion")})
            if (idx + 1) % 25 == 0 or (idx + 1) == len(cases):
                log(f"  [{tag}] {idx+1}/{len(cases)} acc={100*correct/(idx+1):.1f}% "
                    f"(loose={100*loose_ok/(idx+1):.1f}%) tps={tot_toks/max(1e-3, time.time()-t0):.1f}")

    dt = round(time.time() - t0, 1)
    peak_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    summary = {
        "tag": tag, "model": name, "mode": "official_parallel_kv_d8_p2",
        "model_sha256": meta["model_sha256"], "task": task, "n": len(cases),
        "correct": correct, "accuracy": round(100.0 * correct / len(cases), 2),
        "wilson_95ci": wilson_ci(correct, len(cases)),
        "loose_correct": loose_ok, "loose_accuracy": round(100.0 * loose_ok / len(cases), 2),
        "judge_fn_count": loose_ok - correct,
        "judge_fn_samples": fn_candidates,
        "sample_errors": sample_errors,
        "avg_tokens": round(tot_toks / max(1, len(cases)), 1),
        "hit_max_new": hit_max, "seconds": dt,
        "tps": round(tot_toks / max(1e-3, dt), 2),
        "peak_vram_mb": peak_mb,
        "items_file": str(out_jsonl),
    }
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    del engine, model
    clear_cuda()
    return summary


# --------------------------------------------------------------------------- #
# MiniCPM5 (standard HF LlamaForCausalLM) evaluator with exact dual-stop audit
# --------------------------------------------------------------------------- #
@torch.inference_mode()
def eval_hf_task(
    name: str,
    model_dir: Path,
    task: str,
    limit: int,
    prompt_mode: str = "raw_fewshot",  # raw_fewshot | chat_nothink
) -> dict:
    tag = f"{name}_{task}_{prompt_mode}"
    out_json = OUT_DIR / f"{tag}.json"
    out_jsonl = OUT_DIR / f"{tag}_items.jsonl"
    if out_json.exists():
        log(f"[{tag}] cached -> skip")
        return json.loads(out_json.read_text(encoding="utf-8"))

    cases = pe._load_cases(task)[:limit]
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=torch.bfloat16).cuda().eval()
    eos_ids = model.config.eos_token_id
    if not isinstance(eos_ids, list):
        eos_ids = [eos_ids if eos_ids is not None else tok.eos_token_id]
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_ids[0]
    torch.cuda.reset_peak_memory_stats()

    if prompt_mode == "raw_fewshot":
        if task == "gsm8k":
            gen_stops = ("Question:", "\nQuestion:")
            official_stops = ("Question:", "</s>", "<|im_end|>", "\n\n")
            max_new = 512
        else:
            gen_stops = ("Problem:", "\nProblem:")
            official_stops = ("Problem:", "</s>", "<|im_end|>")
            max_new = 1024
    else:
        gen_stops = ()
        official_stops = ("</s>", "<|im_end|>")
        max_new = 512 if task == "gsm8k" else 1024

    correct_para = 0      # paragraph-safe stop (no premature \n\n cut)
    correct_official = 0  # strict public_eval stop (including \n\n on gsm8k)
    loose_ok = 0
    fn_candidates = []
    nn_diff_samples = []
    sample_errors = []
    tot_toks = 0
    hit_max = 0
    has_think_cnt = 0
    t0 = time.time()

    with open(out_jsonl, "w", encoding="utf-8") as jf:
        for idx, case in enumerate(cases):
            if prompt_mode == "raw_fewshot":
                prompt_text = case["prompt"]
            else:
                if task == "gsm8k":
                    q_raw = case["prompt"].split("Question:")[-1].replace("\nAnswer:", "").strip()
                    user_msg = f"{q_raw}\nSolve step by step and end with 'So the answer is X.'."
                else:
                    q_raw = case["prompt"].split("Problem:\n")[-1].replace("\n\nSolution:", "").strip()
                    user_msg = f"{q_raw}\nSolve step by step and put your final answer inside \\boxed{{}}."
                prompt_text = tok.apply_chat_template(
                    [{"role": "user", "content": user_msg}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=False,
                )

            enc = tok(prompt_text, add_special_tokens=(prompt_mode == "raw_fewshot"), return_tensors="pt")
            ids = enc["input_ids"].cuda()
            mask = torch.ones_like(ids)
            sc_list = StoppingCriteriaList()
            stopper = None
            if gen_stops:
                stopper = StopOnStrings(tok, ids.shape[1], gen_stops)
                sc_list.append(stopper)

            ti = time.time()
            out = model.generate(
                ids,
                attention_mask=mask,
                max_new_tokens=max_new,
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=eos_ids,
                stopping_criteria=sc_list if len(sc_list) else None,
            )
            gen_ids = out[0, ids.shape[1]:].tolist()
            n_gen = len(gen_ids)
            tot_toks += n_gen
            stopped_eos = bool(gen_ids and gen_ids[-1] in eos_ids)
            if n_gen >= max_new and not stopped_eos and (stopper is None or stopper.hit_stop is None):
                hit_max += 1
            raw_comp = tok.decode(gen_ids, skip_special_tokens=False)
            if "<think>" in raw_comp:
                has_think_cnt += 1

            comp_para, stop_hit = truncate_at_stops(raw_comp, (*gen_stops, "</s>", "<|im_end|>"))
            comp_off, _ = truncate_at_stops(raw_comp, official_stops)

            ok_para = bool(pe._grade_gen(case, comp_para, "export"))
            ok_off = bool(pe._grade_gen(case, comp_off, "export"))
            lok = ok_para or (
                loose_gsm_check(comp_para, case["gold"])
                if task == "gsm8k"
                else loose_math_check(comp_para, case["gold"])
            )
            correct_para += int(ok_para)
            correct_official += int(ok_off)
            loose_ok += int(lok)

            pred_s = numeric_answer(comp_para) if task == "gsm8k" else (
                remove_boxed(last_boxed_only_string(comp_para)) if last_boxed_only_string(comp_para) else ""
            )
            row = {
                "idx": idx, "id": case["id"], "gold": str(case["gold"]),
                "pred": str(pred_s)[:80],
                "ok": ok_para, "ok_strict_nn": ok_off, "loose_ok": lok,
                "gen_tokens": n_gen, "stopped_eos": stopped_eos, "stop_hit": stop_hit,
                "sec": round(time.time() - ti, 2),
                "completion": comp_para[:600],
            }
            jf.write(json.dumps(row, ensure_ascii=False) + "\n")
            if ok_para != ok_off and len(nn_diff_samples) < 5:
                nn_diff_samples.append({"idx": idx, "ok_para": ok_para, "ok_strict_nn": ok_off, "gold": row["gold"], "pred": row["pred"]})
            if lok and not ok_para and len(fn_candidates) < 6:
                fn_candidates.append(row)
            elif not ok_para and len(sample_errors) < 3:
                sample_errors.append({k: row[k] for k in ("idx", "gold", "pred", "gen_tokens", "completion")})
            if (idx + 1) % 25 == 0 or (idx + 1) == len(cases):
                log(f"  [{tag}] {idx+1}/{len(cases)} acc={100*correct_para/(idx+1):.1f}% "
                    f"(strict_nn={100*correct_official/(idx+1):.1f}%, loose={100*loose_ok/(idx+1):.1f}%) "
                    f"tps={tot_toks/max(1e-3, time.time()-t0):.1f}")

    dt = round(time.time() - t0, 1)
    peak_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    summary = {
        "tag": tag, "model": name, "mode": prompt_mode, "task": task, "n": len(cases),
        "correct": correct_para, "accuracy": round(100.0 * correct_para / len(cases), 2),
        "wilson_95ci": wilson_ci(correct_para, len(cases)),
        "strict_nn_correct": correct_official,
        "strict_nn_accuracy": round(100.0 * correct_official / len(cases), 2),
        "nn_diff_count": correct_para - correct_official,
        "nn_diff_samples": nn_diff_samples,
        "loose_correct": loose_ok, "loose_accuracy": round(100.0 * loose_ok / len(cases), 2),
        "judge_fn_count": loose_ok - correct_para,
        "judge_fn_samples": fn_candidates,
        "sample_errors": sample_errors,
        "think_tag_count": has_think_cnt,
        "avg_tokens": round(tot_toks / max(1, len(cases)), 1),
        "hit_max_new": hit_max, "seconds": dt,
        "tps": round(tot_toks / max(1e-3, dt), 2),
        "peak_vram_mb": peak_mb,
        "items_file": str(out_jsonl),
    }
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    del model
    clear_cuda()
    return summary


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    wiki_text = load_wiki_text()

    models = [
        ("Recurloop-400M", ROOT / "models" / "base" / "Recurloop" / "Recurloop-400M", "recurloop"),
        ("Recurloop-766M", ROOT / "models" / "base" / "Recurloop" / "Recurloop-766M", "recurloop"),
        ("MiniCPM5-1B-Base", ROOT / "models" / "base" / "openbmb" / "MiniCPM-5" / "MiniCPM5-1B-Base", "minicpm5"),
        ("MiniCPM5-1B", ROOT / "models" / "base" / "openbmb" / "MiniCPM-5" / "MiniCPM5-1B", "minicpm5"),
    ]

    report: dict = {
        "stage": "Stage 2 - Unified Baseline Evaluation",
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "wiki": {},
        "evals": {},
        "reused_official": {},
    }

    # 1. WikiText-2 fair cross-tokenizer BPB & PPL for all 4 models (~30s total)
    log("=== STEP 2.1: WikiText-2 BPB & PPL (4 models, identical 64KB UTF-8 slice) ===")
    for name, mdir, fam in models:
        report["wiki"][name] = eval_wiki_bpb(name, mdir, fam, wiki_text)

    # 2. MiniCPM5-1B-Base (raw 8-shot GSM8K-100 & 4-shot MATH500-100)
    log("=== STEP 2.2: MiniCPM5-1B-Base GSM8K-100 & MATH500-100 (raw few-shot) ===")
    m_base = ROOT / "models" / "base" / "openbmb" / "MiniCPM-5" / "MiniCPM5-1B-Base"
    report["evals"]["MiniCPM5-1B-Base_gsm8k_raw"] = eval_hf_task("MiniCPM5-1B-Base", m_base, "gsm8k", 100, "raw_fewshot")
    report["evals"]["MiniCPM5-1B-Base_math500_raw"] = eval_hf_task("MiniCPM5-1B-Base", m_base, "math500", 100, "raw_fewshot")

    # 3. MiniCPM5-1B (raw few-shot GSM8K-100 & MATH500-100 + chat non-thinking GSM8K-100)
    log("=== STEP 2.3: MiniCPM5-1B GSM8K-100 & MATH500-100 (raw few-shot + chat_nothink) ===")
    m_inst = ROOT / "models" / "base" / "openbmb" / "MiniCPM-5" / "MiniCPM5-1B"
    report["evals"]["MiniCPM5-1B_gsm8k_raw"] = eval_hf_task("MiniCPM5-1B", m_inst, "gsm8k", 100, "raw_fewshot")
    report["evals"]["MiniCPM5-1B_gsm8k_chat_nothink"] = eval_hf_task("MiniCPM5-1B", m_inst, "gsm8k", 100, "chat_nothink")
    report["evals"]["MiniCPM5-1B_math500_raw"] = eval_hf_task("MiniCPM5-1B", m_inst, "math500", 100, "raw_fewshot")

    # 4. Recurloop-400M (official ParallelKV GSM8K-100 & MATH500-100)
    log("=== STEP 2.4: Recurloop-400M GSM8K-100 & MATH500-100 (official ParallelKV) ===")
    m_400 = ROOT / "models" / "base" / "Recurloop" / "Recurloop-400M"
    report["evals"]["Recurloop-400M_gsm8k"] = eval_recurloop_task("Recurloop-400M", m_400, "gsm8k", 100)
    report["evals"]["Recurloop-400M_math500"] = eval_recurloop_task("Recurloop-400M", m_400, "math500", 100)

    # 5. Recurloop-766M (reuse verified 100-item official JSONs + 20-item speed/judge audit)
    log("=== STEP 2.5: Recurloop-766M 20-item speed/judge audit + reuse verified 100-item scores ===")
    m_766 = ROOT / "models" / "base" / "Recurloop" / "Recurloop-766M"
    report["evals"]["Recurloop-766M_gsm8k_audit20"] = eval_recurloop_task("Recurloop-766M", m_766, "gsm8k", 20, "_audit20")
    for key, fname in [
        ("Recurloop-766M_gsm8k100", "baseline_766M_gsm8k100.json"),
        ("Recurloop-766M_math500_100", "math500_base.json"),
    ]:
        fp = ROOT / "runs" / "eval_results" / fname
        report["reused_official"][key] = json.loads(fp.read_text(encoding="utf-8"))

    report["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    report["total_seconds"] = round(time.time() - t_all, 1)
    SUMMARY_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"=== STAGE 2 COMPLETE in {report['total_seconds']}s -> {SUMMARY_PATH} ===")


if __name__ == "__main__":
    main()
