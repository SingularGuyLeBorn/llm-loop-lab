"""Small GSM8K smoke-eval for arbitrary causal LMs (no recurloop runtime)."""
import argparse
import json
import os
import re
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


def extract_answer(text):
    nums = re.findall(r"-?\d[\d,]*", text.replace(",", ""))
    return nums[-1] if nums else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--limit", type=int, default=5)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, torch_dtype=torch.bfloat16,
    ).cuda().eval()
    if not hasattr(model.config, "num_hidden_layers"):
        model.config.num_hidden_layers = getattr(model.config, "core_depth", 8)

    ds = load_dataset("openai/gsm8k", "main", split="test")
    correct = 0
    total = 0
    for i in range(min(args.limit, len(ds))):
        q = ds[i]["question"]
        gold = extract_answer(ds[i]["answer"].split("####")[-1])
        prompt = f"Question: {q}\nAnswer:"
        enc = tok(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **enc, max_new_tokens=96, do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
        text = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        pred = extract_answer(text)
        ok = pred is not None and pred == gold
        correct += int(ok)
        total += 1
        print(f"[eval] {i+1}/{total} pred={pred} gold={gold} ok={ok}", flush=True)

    result = {
        "model": args.model,
        "task": "gsm8k",
        "correct": correct,
        "evaluated": total,
        "accuracy": round(100.0 * correct / max(total, 1), 2),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"[eval] Saved {args.output}: {result}", flush=True)
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
