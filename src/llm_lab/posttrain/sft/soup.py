"""Weight-space interpolation (model soup) between base and tuned checkpoints.

out = base + alpha * (tuned - base).  alpha=0 gives base, alpha=1 gives tuned.
Useful when LoRA fine-tuning hurts benchmark accuracy: a small alpha often
keeps the new signal while recovering the original capability.
"""
import argparse
import hashlib
import json
import os
import shutil

from safetensors.torch import load_file, save_file


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(16 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--tuned", required=True)
    ap.add_argument("--alpha", type=float, default=0.25)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    b = load_file(os.path.join(a.base, "model.safetensors"))
    t = load_file(os.path.join(a.tuned, "model.safetensors"))
    mixed = {}
    for k in b:
        mixed[k] = (b[k].float() + a.alpha * (t[k].float() - b[k].float())).to(b[k].dtype)
    save_file(mixed, os.path.join(a.out, "model.safetensors"))
    for f in ("config.json", "tokenizer.json", "tokenizer_config.json",
              "special_tokens_map.json", "generation_config.json",
              "modeling_recurloop.py", "configuration_recurloop.py"):
        src = os.path.join(a.base, f)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(a.out, f))
    p = json.load(open(os.path.join(a.base, "provenance.json"), encoding="utf-8"))
    p["model_sha256"] = sha(os.path.join(a.out, "model.safetensors"))
    p["tokenizer_sha256"] = sha(os.path.join(a.out, "tokenizer.json"))
    json.dump(p, open(os.path.join(a.out, "provenance.json"), "w", encoding="utf-8"), indent=2)
    print(f"[soup] alpha={a.alpha} -> {a.out} sha={p['model_sha256']}", flush=True)


if __name__ == "__main__":
    main()
