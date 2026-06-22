"""
Chapter 3 — Section 3.2: Supervised Fine-Tuning (SFT) with TRL
Book: RLHF and Language Model Evaluation

Phase 1 of the RLHF pipeline. Fine-tunes a base LLM on instruction-response
pairs using QLoRA. Loss is applied only to response tokens (not prompt tokens).

Dependencies: torch, transformers, trl, peft, datasets
"""

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM
from peft import LoraConfig, get_peft_model


def format_instruction(example: dict) -> dict:
    """
    Format a dataset example into instruction-response string.
    Loss will be computed only on the response part.
    """
    prompt = f"### Instruction:\n{example['instruction']}\n\n"
    if example.get("context"):
        prompt += f"### Context:\n{example['context']}\n\n"
    prompt += f"### Response:\n{example['response']}"
    return {"text": prompt}


def train_sft(
    model_id: str = "meta-llama/Llama-3.1-8B",
    dataset_name: str = "databricks/databricks-dolly-15k",
    output_dir: str = "./llama3-sft-dolly",
    lora_r: int = 16,
    lora_alpha: int = 32,
    learning_rate: float = 2e-5,
    num_epochs: int = 2,
    batch_size: int = 4,
    grad_accum: int = 8,
    max_seq_length: int = 512,
):
    """
    Complete SFT training with QLoRA (4-bit quantization + LoRA).

    SFT Loss (only over response tokens):
        L_SFT(θ) = -Σ_{(x,y)∈D} Σ_t log p_θ(y_t | y_{<t}, x)

    Args:
        model_id:       HuggingFace model identifier
        dataset_name:   Instruction-following dataset
        output_dir:     Output directory for checkpoints
        lora_r:         LoRA rank (higher = more capacity)
        lora_alpha:     LoRA scaling factor (typically 2*r)
        learning_rate:  AdamW learning rate
        num_epochs:     Training epochs
        batch_size:     Per-device batch size
        grad_accum:     Gradient accumulation steps
        max_seq_length: Maximum sequence length
    """
    # 4-bit quantization (QLoRA)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )

    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    dataset = load_dataset(dataset_name, split="train")
    dataset = dataset.map(format_instruction, remove_columns=dataset.column_names)

    # Only compute loss on response tokens (after "### Response:")
    response_template = "### Response:"
    collator = DataCollatorForCompletionOnlyLM(response_template, tokenizer=tokenizer)

    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=learning_rate,
        num_train_epochs=num_epochs,
        logging_steps=50,
        save_steps=500,
        warmup_steps=100,
        bf16=True,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        max_grad_norm=1.0,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        tokenizer=tokenizer,
        data_collator=collator,
        max_seq_length=max_seq_length,
        packing=False,
    )

    trainer.train()
    trainer.save_model(f"{output_dir.rstrip('/')}-final")
    print(f"SFT model saved to {output_dir.rstrip('/')}-final")
    return trainer


if __name__ == "__main__":
    print("SFT Phase 1 — Supervised Fine-Tuning")
    print("=" * 50)
    print("Goal: teach the base model to follow instructions.")
    print("Key design choice: compute loss ONLY on response tokens.")
    print("\nValidation checklist before proceeding to Phase 2:")
    print("  1. Val loss close to train loss (gap < 10%)")
    print("  2. Qualitative: generates coherent responses to test prompts")
    print("  3. No catastrophic forgetting of base capabilities")
    print("  4. Appropriate formatting (paragraphs, lists, code blocks)")
    print("\nTo train: call train_sft() with your model and dataset.")
