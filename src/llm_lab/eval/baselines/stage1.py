"""Stage 1: Verify integrity, tokenizer/EOS/chat-template, VRAM, and clean generation
for the 4 selected core models (2 families x 2 models):
  Family A (native dual-axis looped): Recurloop-400M, Recurloop-766M
  Family B (dense Llama-style):       MiniCPM5-1B-Base, MiniCPM5-1B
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
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HOME"] = str(ROOT / "cache" / "huggingface")

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

# ROOT is defined by the bootstrap block above
OUT = ROOT / "runs" / "eval_results" / "stage1_foundation.json"

MODELS = [
    ("Recurloop-400M", ROOT / "models" / "base" / "Recurloop" / "Recurloop-400M", "recurloop", True),
    ("Recurloop-766M", ROOT / "models" / "base" / "Recurloop" / "Recurloop-766M", "recurloop", True),
    ("MiniCPM5-1B-Base", ROOT / "models" / "base" / "openbmb" / "MiniCPM-5" / "MiniCPM5-1B-Base", "minicpm5", False),
    ("MiniCPM5-1B", ROOT / "models" / "base" / "openbmb" / "MiniCPM-5" / "MiniCPM5-1B", "minicpm5", False),
]

TEST_Q = (
    "There are 15 trees in a grove. Grove workers will plant trees in the grove today. "
    "After they are done, there will be 21 trees. How many trees did the grove workers plant today?"
)
RAW_PROMPT = f"Question: {TEST_Q}\nAnswer: Let's solve step by step."


def sha256_file(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def check_recurloop_gen(model_dir: Path, prompt: str, max_new: int = 64) -> dict:
    sys.path.insert(0, str(ROOT / "repos" / "Recurloop"))
    from recurloop.reference import load_model, greedy_decode  # type: ignore
    t0 = time.time()
    m, tok = load_model(str(model_dir), device="cuda", dtype=torch.bfloat16)
    load_s = round(time.time() - t0, 2)
    vram_load = round(torch.cuda.memory_allocated() / (1024 ** 2), 1)
    n_params = sum(p.numel() for p in m.parameters())
    t1 = time.time()
    out_txt = greedy_decode(m, tok, prompt, max_new_tokens=max_new, depth=8, passes=2)
    gen_s = round(time.time() - t1, 2)
    del m
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "loader": "recurloop.reference",
        "params": n_params,
        "load_s": load_s,
        "vram_load_mb": vram_load,
        "gen_s": gen_s,
        "raw_output": out_txt[:260],
    }


def check_one(name: str, model_dir: Path, family: str, trust_rc: bool) -> dict:
    print(f"\n=== [{name}] {model_dir} ===", flush=True)
    assert model_dir.exists(), f"Missing directory: {model_dir}"

    part_files = list(model_dir.rglob("*.part*"))
    weight_files = sorted(
        [p for p in model_dir.rglob("*") if p.is_file() and p.suffix in (".safetensors", ".bin")]
    )
    weights_info = []
    for wf in weight_files:
        t_h = time.time()
        digest = sha256_file(wf)
        weights_info.append({
            "file": wf.name,
            "bytes": wf.stat().st_size,
            "gb": round(wf.stat().st_size / (1024 ** 3), 3),
            "sha256_prefix": digest[:16],
            "sha256": digest,
            "hash_s": round(time.time() - t_h, 2),
        })
        print(f"  weight {wf.name}: {wf.stat().st_size/1e9:.2f} GB sha256={digest[:16]}...", flush=True)

    cfg = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=trust_rc)
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=trust_rc)

    has_chat = bool(getattr(tok, "chat_template", None))
    special_check = {}
    for s in ("<think>", "</think>", "<|im_end|>", "</s>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(s)
        if tid is not None and tid != tok.unk_token_id:
            special_check[s] = int(tid)

    eos_cfg = getattr(cfg, "eos_token_id", None)
    tok_info = {
        "vocab_size": len(tok),
        "bos_token": repr(tok.bos_token),
        "bos_token_id": tok.bos_token_id,
        "eos_token": repr(tok.eos_token),
        "eos_token_id": tok.eos_token_id,
        "config_eos_token_id": eos_cfg,
        "pad_token": repr(tok.pad_token),
        "pad_token_id": tok.pad_token_id,
        "pad_equals_eos": (tok.pad_token_id == tok.eos_token_id),
        "has_chat_template": has_chat,
        "special_tokens_found": special_check,
    }
    print(f"  tokenizer: vocab={len(tok)} bos={tok.bos_token_id} eos={tok.eos_token_id} "
          f"cfg_eos={eos_cfg} pad={tok.pad_token_id} chat_tpl={has_chat} specials={special_check}", flush=True)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), torch_dtype=torch.bfloat16, trust_remote_code=trust_rc
    ).cuda().eval()
    load_s = round(time.time() - t0, 2)
    n_params = sum(p.numel() for p in model.parameters())
    vram_load_mb = round(torch.cuda.memory_allocated() / (1024 ** 2), 1)

    gen_tests = {}
    eos_ids = eos_cfg if isinstance(eos_cfg, list) else ([tok.eos_token_id] if tok.eos_token_id is not None else None)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (eos_ids[0] if eos_ids else 0)

    def run_gen(label: str, text: str, max_new: int = 128):
        enc = tok(text, return_tensors="pt")
        ids = enc["input_ids"].cuda()
        mask = torch.ones_like(ids)
        t1 = time.time()
        with torch.inference_mode():
            if family == "recurloop":
                # Check standard HF forward + greedy token-by-token or official generate
                out_lg = model(input_ids=ids, depth=8, passes=2, use_cache=False).logits
                fwd_s = round(time.time() - t1, 3)
                # Use official public_eval / reference.py check below; also test model.generate if supported
                try:
                    t2 = time.time()
                    out = model.generate(
                        ids, attention_mask=mask, max_new_tokens=max_new,
                        do_sample=False, pad_token_id=pad_id, eos_token_id=eos_ids,
                    )
                    gen_ids = out[0, ids.shape[1]:].tolist()
                    dt = max(1e-3, time.time() - t2)
                    stopped_eos = bool(eos_ids and gen_ids and gen_ids[-1] in eos_ids)
                    decoded = tok.decode(gen_ids, skip_special_tokens=False)
                    return {
                        "hf_fwd_shape": list(out_lg.shape), "hf_fwd_s": fwd_s,
                        "n_tokens": len(gen_ids), "max_new": max_new,
                        "stopped_eos": stopped_eos, "tps": round(len(gen_ids) / dt, 1),
                        "text_preview": decoded[:280],
                    }
                except Exception as e:
                    return {"hf_fwd_shape": list(out_lg.shape), "hf_fwd_s": fwd_s, "hf_generate_note": str(e)[:180]}
            else:
                out = model.generate(
                    ids, attention_mask=mask, max_new_tokens=max_new,
                    do_sample=False, pad_token_id=pad_id, eos_token_id=eos_ids,
                )
                gen_ids = out[0, ids.shape[1]:].tolist()
                dt = max(1e-3, time.time() - t1)
                stopped_eos = bool(eos_ids and gen_ids and gen_ids[-1] in eos_ids)
                decoded = tok.decode(gen_ids, skip_special_tokens=False)
                return {
                    "n_tokens": len(gen_ids), "max_new": max_new,
                    "stopped_eos": stopped_eos, "tps": round(len(gen_ids) / dt, 1),
                    "has_think_tag": ("<think>" in decoded),
                    "text_preview": decoded[:320],
                }

    gen_tests["raw_completion"] = run_gen("raw", RAW_PROMPT, max_new=128)
    print(f"  raw_gen: {gen_tests['raw_completion']}", flush=True)

    if has_chat:
        try:
            chat_txt = tok.apply_chat_template(
                [{"role": "user", "content": TEST_Q}],
                tokenize=False, add_generation_prompt=True,
            )
            gen_tests["chat_default"] = run_gen("chat_default", chat_txt, max_new=256)
            print(f"  chat_default: tokens={gen_tests['chat_default'].get('n_tokens')} "
                  f"eos={gen_tests['chat_default'].get('stopped_eos')} "
                  f"think={gen_tests['chat_default'].get('has_think_tag')} "
                  f"tps={gen_tests['chat_default'].get('tps')}", flush=True)
            print(f"    preview: {gen_tests['chat_default'].get('text_preview', '')[:180]!r}", flush=True)
        except Exception as e:
            gen_tests["chat_default"] = {"error": str(e)}

        # Also test enable_thinking=False if supported by template
        try:
            chat_nothink = tok.apply_chat_template(
                [{"role": "user", "content": TEST_Q}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            if chat_nothink != chat_txt:
                gen_tests["chat_no_think"] = run_gen("chat_no_think", chat_nothink, max_new=160)
                print(f"  chat_no_think: tokens={gen_tests['chat_no_think'].get('n_tokens')} "
                      f"eos={gen_tests['chat_no_think'].get('stopped_eos')} "
                      f"tps={gen_tests['chat_no_think'].get('tps')}", flush=True)
        except TypeError:
            pass
        except Exception as e:
            gen_tests["chat_no_think"] = {"error": str(e)}

    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    arch_info = {
        "model_type": getattr(cfg, "model_type", None),
        "architectures": getattr(cfg, "architectures", None),
        "hidden_size": getattr(cfg, "hidden_size", getattr(cfg, "n_embd", None)),
        "num_hidden_layers": getattr(cfg, "num_hidden_layers", getattr(cfg, "n_layer", None)),
        "core_iterations": getattr(cfg, "core_iterations", None),
        "passes": getattr(cfg, "passes", None),
        "max_position_embeddings": getattr(cfg, "max_position_embeddings", None),
    }

    return {
        "name": name,
        "family": family,
        "path": str(model_dir),
        "incomplete_parts": len(part_files),
        "weights": weights_info,
        "arch": arch_info,
        "params": n_params,
        "params_M": round(n_params / 1e6, 2),
        "load_s": load_s,
        "vram_load_mb": vram_load_mb,
        "vram_peak_mb": peak_vram_mb,
        "tokenizer": tok_info,
        "gen_tests": gen_tests,
    }


def main() -> None:
    report = {
        "stage": "Stage 1 - Foundation Verification",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "torch": torch.__version__,
        "cuda_device": torch.cuda.get_device_name(0),
        "models": [],
        "assets": {},
    }
    for name, mdir, fam, trc in MODELS:
        report["models"].append(check_one(name, mdir, fam, trc))

    # Also verify cached benches & synthetic datasets exist
    benches_dir = ROOT / "data" / "benches"
    report["assets"]["benches"] = {
        p.name: sum(1 for _ in open(p, encoding="utf-8"))
        for p in sorted(benches_dir.glob("*.jsonl"))
    }
    synth_dir = ROOT / "data" / "synthesis" / "generated"
    report["assets"]["synth_files"] = {
        p.name: sum(1 for _ in open(p, encoding="utf-8"))
        for p in sorted(synth_dir.glob("*.jsonl"))
    }
    report["assets"]["wikitext2_exists"] = (ROOT / "data" / "benches" / "wikitext-2-test.parquet").exists()
    report["assets"]["gsm_symbolic_exists"] = (ROOT / "data" / "raw_datasets" / "apple--GSM-Symbolic" / "main_test.jsonl").exists()
    bbh_dir = ROOT / "data" / "raw_datasets" / "lukaemon--bbh"
    report["assets"]["bbh_parquet_count"] = len(list(bbh_dir.glob("*.parquet"))) if bbh_dir.exists() else 0

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[STAGE 1 OK] saved -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
