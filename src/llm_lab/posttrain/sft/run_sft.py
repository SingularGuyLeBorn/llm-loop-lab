import argparse
import os
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from trl import SFTTrainer, SFTConfig

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--max_steps", type=int, default=5)
    args = parser.parse_args()

    print(f"[SFT] Loading {args.model}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    ).cuda()

    # Use LoRA to keep VRAM well within 16GB and avoid Windows WDDM TDR
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules="all-linear",
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    samples = [
        {"text": "Question: What is 12 + 25?\nAnswer: 12 + 25 = 37."},
        {"text": "Question: What is the capital of France?\nAnswer: The capital of France is Paris."},
        {"text": "Question: If a train travels 60 km in 1 hour, how far does it travel in 2 hours?\nAnswer: 120 km."},
        {"text": "Question: Reverse the word 'hello'.\nAnswer: 'olleh'."},
    ] * 4
    dataset = Dataset.from_list(samples)

    sft_config = SFTConfig(
        output_dir=args.output_dir,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=2,
        max_steps=args.max_steps,
        learning_rate=2e-4,
        bf16=True,
        gradient_checkpointing=False,
        logging_steps=1,
        save_strategy="no",
        max_length=256,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=dataset,
        processing_class=tokenizer,
    )
    result = trainer.train()
    print(f"[SFT] Done {args.model}: loss={result.training_loss:.4f}", flush=True)
    torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
