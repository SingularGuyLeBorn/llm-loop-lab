"""Merge a LoRA adapter into a Recurloop base and make an eval-ready folder."""
import argparse
import hashlib
import json
import os
import shutil

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(16 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.base, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        a.base, trust_remote_code=True, torch_dtype=torch.bfloat16,
    )
    model = PeftModel.from_pretrained(model, a.adapter)
    model = model.merge_and_unload()
    model.save_pretrained(a.out, safe_serialization=True)
    tok.save_pretrained(a.out)
    shutil.copy(os.path.join(a.base, "tokenizer.json"), os.path.join(a.out, "tokenizer.json"))
    p = json.load(open(os.path.join(a.base, "provenance.json"), encoding="utf-8"))
    p["model_sha256"] = sha(os.path.join(a.out, "model.safetensors"))
    p["tokenizer_sha256"] = sha(os.path.join(a.out, "tokenizer.json"))
    with open(os.path.join(a.out, "provenance.json"), "w", encoding="utf-8") as f:
        json.dump(p, f, indent=2)
    print(f"[merge] saved {a.out}; sha={p['model_sha256']}", flush=True)


if __name__ == "__main__":
    main()
