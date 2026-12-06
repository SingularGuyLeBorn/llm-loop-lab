import argparse
import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

def reward_len_and_digit(completions, **kwargs):
    rewards = []
    for c in completions:
        score = 0.0
        if any(ch.isdigit() for ch in c):
            score += 0.5
        if 5 <= len(c) <= 100:
            score += 0.5
        rewards.append(score)
    return rewards

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--max_steps", type=int, default=2)
    args = parser.parse_args()

    print(f"[RL/GRPO] Loading {args.model}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    ).cuda()
    model.config.use_cache = False
    model.generation_config.use_cache = False
    if not hasattr(model.config, "num_hidden_layers"):
        model.config.num_hidden_layers = getattr(model.config, "core_depth", 8)

    peft_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules="all-linear",
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    dataset = Dataset.from_list([
        {"prompt": "Question: What is 3 + 4?\nAnswer:"},
        {"prompt": "Question: What is 5 + 2?\nAnswer:"},
        {"prompt": "Question: What is 6 + 1?\nAnswer:"},
        {"prompt": "Question: What is 9 - 3?\nAnswer:"},
    ])

    grpo_config = GRPOConfig(
        output_dir=args.output_dir,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=1,
        num_generations=2,
        max_completion_length=16,
        generation_kwargs={"min_new_tokens": 16, "max_new_tokens": 16},
        max_steps=args.max_steps,
        learning_rate=1e-5,
        bf16=True,
        gradient_checkpointing=False,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
    )

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward_len_and_digit,
        args=grpo_config,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    result = trainer.train()
    print(f"[RL/GRPO] Done {args.model}: loss={result.training_loss:.4f}", flush=True)
    torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
