"""
Chapter 5 — Section 5.3: DPO Training with TRL
Book: RLHF and Language Model Evaluation

Direct Preference Optimization — eliminates the reward model by reparameterizing
the RLHF objective directly in terms of the policy ratio π_θ / π_ref.

DPO Loss:
    L_DPO = -E[(x,y_w,y_l)] [ log σ( β * log(π_θ(y_w|x)/π_ref(y_w|x))
                                       - β * log(π_θ(y_l|x)/π_ref(y_l|x)) ) ]

Dependencies: torch, transformers, trl, peft, datasets
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import DPOTrainer, DPOConfig
from datasets import load_dataset
from peft import LoraConfig, get_peft_model


def format_dpo_dataset(example: dict) -> dict:
    """Format UltraFeedback example to DPO format: prompt, chosen, rejected."""
    return {
        "prompt": example["prompt"],
        "chosen": example["chosen"][1]["content"],
        "rejected": example["rejected"][1]["content"],
    }


def train_dpo(
    model_name: str = "meta-llama/Llama-3.1-8B-sft",
    dataset_name: str = "HuggingFaceH4/ultrafeedback_binarized",
    output_dir: str = "./llama3-dpo",
    beta: float = 0.1,
    lora_r: int = 64,
    lora_alpha: int = 128,
    learning_rate: float = 5e-7,
    num_epochs: int = 1,
    batch_size: int = 2,
    grad_accum: int = 8,
    max_length: int = 1024,
    max_prompt_length: int = 512,
):
    """
    Complete DPO training with TRL + QLoRA.

    DPO derivation (Rafailov et al., 2023):
        1. RLHF optimal policy: π*(y|x) = π_ref(y|x) * exp(r(x,y)/β) / Z(x)
        2. Invert: r(x,y) = β * log(π*(y|x)/π_ref(y|x)) + β*log(Z(x))
        3. Substitute into Bradley-Terry: Z(x) cancels in pairwise comparison
        4. Result: train directly on preference pairs without reward model

    Advantages over PPO:
        - 2x fewer models in memory (no reward, no value model)
        - No rollout generation during training
        - More stable (supervised learning objective)
        - Same optimal policy (under Bradley-Terry assumptions)

    Args:
        model_name:        SFT model (base for DPO)
        dataset_name:      Preference dataset (prompt, chosen, rejected)
        output_dir:        Output directory
        beta:              Temperature β — controls deviation from π_ref
                           Low β → more deviation; High β → stays close to π_ref
        lora_r:            LoRA rank (64 recommended for DPO)
        lora_alpha:        LoRA scaling (typically 2*r)
        learning_rate:     DPO LR (very sensitive — start at 5e-7)
        num_epochs:        Training epochs
        batch_size:        Per-device batch size
        grad_accum:        Gradient accumulation steps
        max_length:        Max total sequence length
        max_prompt_length: Max prompt length (rest is for response)
    """
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name, quantization_config=bnb_config, device_map="auto"
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token

    # Reference model — frozen SFT copy
    ref_model = AutoModelForCausalLM.from_pretrained(
        model_name, quantization_config=bnb_config, device_map="auto"
    )

    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    dataset = load_dataset(dataset_name)
    train_dataset = dataset["train_prefs"].map(format_dpo_dataset)
    eval_dataset = dataset["test_prefs"].map(format_dpo_dataset)

    dpo_config = DPOConfig(
        beta=beta,
        output_dir=output_dir,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=learning_rate,
        num_train_epochs=num_epochs,
        bf16=True,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=250,
        save_strategy="steps",
        save_steps=500,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        max_length=max_length,
        max_prompt_length=max_prompt_length,
        remove_unused_columns=False,
        report_to="wandb",
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=ref_model,
        args=dpo_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
    )

    trainer.train()
    trainer.save_model(f"{output_dir}-final")
    print(f"DPO model saved to {output_dir}-final")
    return trainer


if __name__ == "__main__":
    print("DPO Training — Direct Preference Optimization")
    print("=" * 50)
    print("\nCommon DPO pitfalls:")
    pitfalls = [
        ("Length bias", "Chosen longer than rejected → model learns to prefer length. Fix: length-normalize or filter."),
        ("β too low", "< 0.01 → potential reward hacking. Fix: start at β=0.1."),
        ("LR too high", "> 1e-6 on 7B → instability. Fix: start at 5e-7."),
        ("Too few steps", "< 500 gradient steps → minimal effect. Fix: at least 1 epoch."),
        ("Data contamination", "Benchmark prompts in training data. Fix: decontaminate."),
    ]
    for issue, fix in pitfalls:
        print(f"  [{issue}] {fix}")
    print("\nβ selection guide:")
    print("  β=0.01-0.05: High deviation from π_ref, risk of overfitting")
    print("  β=0.1:       Good starting point (default)")
    print("  β=0.3-0.5:   Conservative — model stays close to SFT")
