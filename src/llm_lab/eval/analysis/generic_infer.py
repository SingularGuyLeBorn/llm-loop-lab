"""Generic causal-LM inference smoke test (no recurloop runtime)."""
import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--prompt", default="The capital of France is")
ap.add_argument("--max-new-tokens", type=int, default=32)
a = ap.parse_args()

tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(
    a.model, trust_remote_code=True, torch_dtype=torch.bfloat16,
).cuda().eval()
if not hasattr(model.config, "num_hidden_layers"):
    model.config.num_hidden_layers = getattr(model.config, "core_depth", 8)
enc = tok(a.prompt, return_tensors="pt").to(model.device)
with torch.no_grad():
    out = model.generate(
        **enc, max_new_tokens=a.max_new_tokens, do_sample=False,
        pad_token_id=tok.pad_token_id,
    )
print(tok.decode(out[0], skip_special_tokens=True), flush=True)
torch.cuda.empty_cache()
