"""Multi-model soup: out = base + sum_i alpha_i * (tuned_i - base)."""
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
    ap.add_argument("--tuned", action="append", required=True,
                    help="path=alpha, repeatable")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pairs = []
    for spec in a.tuned:
        path, alpha = spec.rsplit("=", 1)
        pairs.append((path, float(alpha)))
    os.makedirs(a.out, exist_ok=True)
    b = load_file(os.path.join(a.base, "model.safetensors"))
    mixed = {k: v.float() for k, v in b.items()}
    for path, alpha in pairs:
        t = load_file(os.path.join(path, "model.safetensors"))
        for k in mixed:
            mixed[k] += alpha * (t[k].float() - b[k].float())
        del t
    out = {k: v.to(b[k].dtype) for k, v in mixed.items()}
    save_file(out, os.path.join(a.out, "model.safetensors"))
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
    print(f"[soup-multi] {pairs} -> {a.out} sha={p['model_sha256']}", flush=True)


if __name__ == "__main__":
    main()
