"""Stage 3: Self-contained LoRA SFT + Model Soup (alpha 0.25, 0.50, 1.0) on the 4 core models.

Reuses already-verified Recurloop-766M numbers (base 52%, alpha=0.10/0.20/0.25/0.35/0.50/1.0 = 58/57/61/57/41/19%).
Runs SFT (60 steps, lr=1e-4, r=16, gen_stage3_cot.jsonl) + merge + soup(0.25, 0.50, 1.0) + GSM8K-100 eval for:
  - Recurloop-400M
  - MiniCPM5-1B-Base
  - MiniCPM5-1B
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
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HOME"] = str(ROOT / "cache" / "huggingface")

import torch
from datasets import Dataset, load_dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

# ROOT is defined by the bootstrap block above
REPO = ROOT / "repos" / "Recurloop"
PY = str(ROOT / "envs" / "recurloop" / "Scripts" / "python.exe")
DATA = ROOT / "data" / "synthesis" / "generated" / "gen_stage3_cot.jsonl"
OUT_ROOT = ROOT / "runs" / "stage3"
SUMMARY_PATH = ROOT / "runs" / "stage3_sft_soup.json"

sys.path.insert(0, str(REPO))
from evaluation.public_eval import _GSM8K_8SHOT  # noqa: E402
from evaluation.score_corrections import numeric_answer  # noqa: E402


def clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_sft(mpath: str, adapter_dir: Path, trust_rc: bool) -> None:
    if (adapter_dir / "adapter_config.json").exists():
        return
    print(f"[{time.strftime('%H:%M:%S')}] SFT {mpath} -> {adapter_dir}", flush=True)
    rows = [json.loads(l) for l in open(DATA, encoding="utf-8") if l.strip()]
    ds = Dataset.from_list([{"text": r["text"]} for r in rows])

    tok = AutoTokenizer.from_pretrained(mpath, trust_remote_code=trust_rc, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        mpath, torch_dtype=torch.bfloat16, trust_remote_code=trust_rc, local_files_only=True
    ).cuda()
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, target_modules="all-linear",
        lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    ))
    cfg = SFTConfig(
        output_dir=str(adapter_dir),
        max_steps=60,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=1e-4,
        lr_scheduler_type="cosine",
        warmup_steps=5,
        logging_steps=15,
        save_strategy="no",
        bf16=True,
        gradient_checkpointing=False,
        max_length=384,
        dataset_text_field="text",
        report_to="none",
        seed=42,
    )
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok)
    res = trainer.train()
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    tok.save_pretrained(str(adapter_dir))
    print(f"[{time.strftime('%H:%M:%S')}] SFT done loss={res.training_loss:.4f}", flush=True)
    del trainer, model
    clear_cuda()


def merge_and_soup(base_path: str, adapter_path: Path, merged_path: Path, alphas: tuple[float, ...], mdir: Path) -> None:
    if not (merged_path / "config.json").exists():
        print(f"[{time.strftime('%H:%M:%S')}] Merging -> {merged_path}", flush=True)
        base = AutoModelForCausalLM.from_pretrained(base_path, torch_dtype=torch.bfloat16, trust_remote_code=True, local_files_only=True)
        tok = AutoTokenizer.from_pretrained(base_path, trust_remote_code=True, local_files_only=True)
        peft_m = PeftModel.from_pretrained(base, str(adapter_path))
        merged = peft_m.merge_and_unload()
        merged_path.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(str(merged_path))
        tok.save_pretrained(str(merged_path))
        for f in Path(base_path).glob("*.py"):
            shutil.copy2(f, merged_path / f.name)
        del peft_m, merged, base
        gc.collect()

    for alpha in alphas:
        if alpha >= 1.0:
            continue
        tag = f"a{str(alpha).replace('.', '')}"
        soup_dir = mdir / f"soup_{tag}"
        if (soup_dir / "config.json").exists():
            continue
        print(f"[{time.strftime('%H:%M:%S')}] Soup alpha={alpha} -> {soup_dir}", flush=True)
        b_sd = AutoModelForCausalLM.from_pretrained(base_path, torch_dtype=torch.bfloat16, trust_remote_code=True, local_files_only=True).state_dict()
        m_model = AutoModelForCausalLM.from_pretrained(str(merged_path), torch_dtype=torch.bfloat16, trust_remote_code=True, local_files_only=True)
        m_sd = m_model.state_dict()
        for k in m_sd:
            if k in b_sd and m_sd[k].is_floating_point():
                m_sd[k] = (1.0 - alpha) * b_sd[k] + alpha * m_sd[k]
        m_model.load_state_dict(m_sd)
        soup_dir.mkdir(parents=True, exist_ok=True)
        m_model.save_pretrained(str(soup_dir))
        tok = AutoTokenizer.from_pretrained(str(merged_path), trust_remote_code=True, local_files_only=True)
        tok.save_pretrained(str(soup_dir))
        for f in Path(base_path).glob("*.py"):
            shutil.copy2(f, soup_dir / f.name)
        del b_sd, m_sd, m_model
        gc.collect()


@torch.inference_mode()
def eval_minicpm_gsm8k(model_dir: Path, out_json: Path, limit: int = 100) -> float:
    if out_json.exists():
        return float(json.loads(out_json.read_text(encoding="utf-8"))["accuracy"])
    ds = load_dataset("openai/gsm8k", "main", split="test")
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(str(model_dir), torch_dtype=torch.bfloat16, local_files_only=True).cuda().eval()
    eos_ids = model.config.eos_token_id
    if not isinstance(eos_ids, list):
        eos_ids = [eos_ids if eos_ids is not None else tok.eos_token_id]
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_ids[0]

    correct = 0
    for i in range(limit):
        ex = ds[i]
        gold = numeric_answer(ex["answer"].split("####")[-1].strip())
        prompt = f"{_GSM8K_8SHOT}Question: {ex['question']}\nAnswer:"
        enc = tok(prompt, return_tensors="pt")
        ids = enc["input_ids"].cuda()
        out = model.generate(
            ids, attention_mask=torch.ones_like(ids),
            max_new_tokens=384, do_sample=False,
            pad_token_id=pad_id, eos_token_id=eos_ids,
        )
        comp = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        for st in ("Question:", "\nQuestion:"):
            if st in comp:
                comp = comp.split(st)[0]
        if numeric_answer(comp) == gold and gold != "":
            correct += 1
        if (i + 1) % 25 == 0:
            print(f"  [eval {model_dir.name}] {i+1}/{limit} acc={100*correct/(i+1):.1f}%", flush=True)
    acc = round(100.0 * correct / limit, 2)
    out_json.write_text(json.dumps({"model": str(model_dir), "correct": correct, "n": limit, "accuracy": acc}, indent=2), encoding="utf-8")
    del model
    clear_cuda()
    return acc


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    results: dict = {
        "stage": "Stage 3 - LoRA SFT + Model Soup",
        "reused_766M": {
            "base": 52.0, "alpha_0.10": 58.0, "alpha_0.20": 57.0,
            "alpha_0.25": 61.0, "alpha_0.35": 57.0, "alpha_0.50": 41.0, "alpha_1.0": 19.0,
            "formatmix_0.25": 64.0,
        },
        "models": {},
    }

    targets = [
        ("Recurloop-400M", str(ROOT / "models" / "base" / "Recurloop" / "Recurloop-400M"), "recurloop"),
        ("MiniCPM5-1B-Base", str(ROOT / "models" / "base" / "openbmb" / "MiniCPM-5" / "MiniCPM5-1B-Base"), "minicpm5"),
        ("MiniCPM5-1B", str(ROOT / "models" / "base" / "openbmb" / "MiniCPM-5" / "MiniCPM5-1B"), "minicpm5"),
    ]

    for name, mpath, fam in targets:
        mdir = OUT_ROOT / name
        adapter_dir = mdir / "adapter"
        merged_dir = mdir / "merged"
        mdir.mkdir(parents=True, exist_ok=True)

        run_sft(mpath, adapter_dir, trust_rc=(fam == "recurloop"))
        merge_and_soup(mpath, adapter_dir, merged_dir, (0.25, 0.50, 1.0), mdir)

        model_res = {}
        for alpha in (0.25, 0.50, 1.0):
            tag = f"a{str(alpha).replace('.', '')}"
            soup_dir = mdir / f"soup_{tag}" if alpha < 1.0 else merged_dir
            eval_out = mdir / f"gsm8k100_{tag}.json"
            if fam == "recurloop":
                if not eval_out.exists():
                    rc = subprocess.call([
                        PY, "-m", "evaluation.public_eval",
                        "--model", str(soup_dir), "--task", "gsm8k",
                        "--limit", "100", "--depth", "8", "--passes", "2",
                        "--output", str(eval_out),
                    ], cwd=str(REPO), env={**os.environ, "PYTHONIOENCODING": "utf-8", "HF_HUB_OFFLINE": "1", "HF_HOME": str(ROOT / "cache" / "huggingface")})
                    if rc != 0:
                        model_res[f"alpha_{alpha}"] = {"error": f"eval rc={rc}"}
                        continue
                d = json.loads(eval_out.read_text(encoding="utf-8"))
                acc = d["tasks"]["gsm8k"]["accuracy"]
            else:
                acc = eval_minicpm_gsm8k(soup_dir, eval_out, limit=100)
            model_res[f"alpha_{alpha}"] = acc
            print(f"[{name} alpha={alpha}] gsm8k100 = {acc}%", flush=True)

        results["models"][name] = model_res
        SUMMARY_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"=== STAGE 3 COMPLETE -> {SUMMARY_PATH} ===", flush=True)


if __name__ == "__main__":
    main()
