"""On-policy distillation (OPD) smoke test.

The student samples completions for a small set of prompts. A frozen copy of
the same base model (LoRA adapters disabled) acts as the teacher and provides
token-level distributions. The student is trained to minimise the forward KL
between the teacher and itself on its own on-policy samples. This keeps a
single model in GPU memory, so it fits comfortably in 16 GB together with LoRA.
"""
import argparse
import os
import torch
import torch.nn.functional as F
from datasets import Dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPTS = [
    "Question: What is 12 + 25?\nAnswer:",
    "Question: What is the capital of France?\nAnswer:",
    "Question: If a train travels 60 km in 1 hour, how far in 2 hours?\nAnswer:",
    "Question: Reverse the word 'hello'.\nAnswer:",
    "Question: What is 3 + 4?\nAnswer:",
    "Question: What is 9 - 3?\nAnswer:",
    "Question: How many days are in a week?\nAnswer:",
    "Question: What is 100 divided by 4?\nAnswer:",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--max_steps", type=int, default=2)
    ap.add_argument("--max_new_tokens", type=int, default=24)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--adapter", default=None,
                    help="continue OPD from an existing LoRA adapter")
    ap.add_argument("--teacher", default=None,
                    help="optional external teacher checkpoint (e.g. Recurloop-1.3B)")
    args = ap.parse_args()

    print(f"[OPD] Loading {args.model} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, torch_dtype=torch.bfloat16,
    ).cuda()
    model.config.use_cache = False
    if not hasattr(model.config, "num_hidden_layers"):
        model.config.num_hidden_layers = getattr(model.config, "core_depth", 8)

    lcfg = LoraConfig(
        r=8, lora_alpha=16, target_modules="all-linear", lora_dropout=0.05,
        bias="none", task_type="CAUSAL_LM",
    )
    if args.adapter:
        student = PeftModel.from_pretrained(model, args.adapter, is_trainable=True)
        print(f"[OPD] resumed adapter from {args.adapter}", flush=True)
    else:
        student = get_peft_model(model, lcfg)
    student.print_trainable_parameters()
    teacher_model = None
    if args.teacher:
        print(f"[OPD] external teacher: {args.teacher}", flush=True)
        teacher_model = AutoModelForCausalLM.from_pretrained(
            args.teacher, trust_remote_code=True, torch_dtype=torch.bfloat16,
        ).cuda().eval()
        for p in teacher_model.parameters():
            p.requires_grad_(False)
    student.train()
    opt = torch.optim.AdamW(
        [p for p in student.parameters() if p.requires_grad], lr=args.lr,
    )

    device = next(student.parameters()).device
    for step in range(args.max_steps):
        prompt = PROMPTS[step % len(PROMPTS)]
        enc = tok(prompt, return_tensors="pt").to(device)
        # On-policy rollout from the student.
        with torch.no_grad():
            gen = student.generate(
                **enc, max_new_tokens=args.max_new_tokens, do_sample=True,
                temperature=1.0, top_p=0.9, pad_token_id=tok.pad_token_id,
            )
        completion = gen[0, enc["input_ids"].shape[1]:]
        if completion.numel() == 0:
            print(f"[OPD] step {step}: empty rollout, skipped", flush=True)
            continue
        seq = torch.cat([enc["input_ids"], completion.unsqueeze(0)], dim=1)
        labels = seq.clone()
        labels[:, :enc["input_ids"].shape[1]] = -100

        # Teacher = external checkpoint, or frozen base weights (adapters off).
        if teacher_model is not None:
            with torch.no_grad():
                t_logits = teacher_model(input_ids=seq).logits.float()
        else:
            with torch.no_grad(), student.disable_adapter():
                t_logits = student(input_ids=seq).logits.float()
        s_logits = student(input_ids=seq).logits.float()

        n = labels.shape[1]
        mask = labels[:, 1:] != -100
        t = F.log_softmax(t_logits[:, :-1, :], dim=-1)
        s = F.log_softmax(s_logits[:, :-1, :], dim=-1)
        kl = F.kl_div(s, t, reduction="none", log_target=True).sum(-1)
        loss = (kl * mask).sum() / mask.sum().clamp(min=1)

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in student.parameters() if p.requires_grad], 1.0,
        )
        opt.step()
        text = tok.decode(completion, skip_special_tokens=True)
        print(f"[OPD] step {step}: loss={loss.item():.4f} completion={text[:80]!r}", flush=True)

    print(f"[OPD] Done {args.model}: steps={args.max_steps}", flush=True)
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        student.save_pretrained(args.output_dir)
        print(f"[OPD] adapter saved to {args.output_dir}", flush=True)
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
