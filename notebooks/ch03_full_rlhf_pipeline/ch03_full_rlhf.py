"""
Chapter 3 — Section 3.3: Complete RLHF Pipeline with TRL PPOTrainer
Book: RLHF and Language Model Evaluation

Phase 3: PPO optimization using the reward model as quality signal.
Requires four models: policy (π_θ), reference (π_ref), reward (r_φ), value (V_ψ).

Dependencies: torch, transformers, trl, peft, datasets
"""

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
)
from trl import PPOTrainer, PPOConfig, AutoModelForCausalLMWithValueHead
from datasets import load_dataset
from peft import LoraConfig


def extract_prompt(example: dict) -> dict:
    """Extract prompt from Anthropic HH-RLHF chosen response."""
    return {"query": example["chosen"].split("Assistant:")[0].strip()}


def run_ppo_training(
    model_name: str = "meta-llama/Llama-3.1-8B-sft",
    reward_model_name: str = "llama3-reward-model",
    output_dir: str = "llama3-rlhf-final",
    learning_rate: float = 1e-6,
    batch_size: int = 32,
    mini_batch_size: int = 4,
    ppo_epochs: int = 4,
    init_kl_coef: float = 0.02,
    target_kl: float = 6.0,
    max_new_tokens: int = 128,
    temperature: float = 0.7,
):
    """
    Full RLHF Phase 3: PPO alignment with KL-penalized reward.

    RLHF Objective:
        max_π E_{x~D, y~π} [r_φ(x,y)] − β * KL(π(·|x) || π_ref(·|x))

    Four models in memory:
        1. Policy model (π_θ)     — trained
        2. Reference model (π_ref) — frozen SFT copy
        3. Reward model (r_φ)     — frozen Phase 2 output
        4. Value model (V_ψ)      — trained alongside policy

    Args:
        model_name:       SFT model from Phase 1
        reward_model_name: Trained reward model from Phase 2
        output_dir:       Save path for aligned model
        learning_rate:    PPO LR (10-100x lower than SFT)
        batch_size:       Rollout batch size
        mini_batch_size:  PPO update mini-batch size
        ppo_epochs:       PPO epochs per batch (2-4 recommended)
        init_kl_coef:     Initial β for KL penalty
        target_kl:        Target KL for adaptive controller
        max_new_tokens:   Max tokens per response
        temperature:      Sampling temperature
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token

    # Policy model with value head (trained)
    policy_model = AutoModelForCausalLMWithValueHead.from_pretrained(
        model_name,
        load_in_4bit=True,
        peft_config=LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"]),
    )

    # Reference model (frozen SFT copy — for KL penalty)
    ref_model = AutoModelForCausalLM.from_pretrained(
        model_name, load_in_4bit=True, device_map="auto"
    )

    # Reward model (frozen Phase 2 output)
    reward_model = AutoModelForSequenceClassification.from_pretrained(
        reward_model_name,
        load_in_4bit=True,
        device_map="auto",
        num_labels=1,
    )

    config = PPOConfig(
        model_name=model_name,
        learning_rate=learning_rate,
        batch_size=batch_size,
        mini_batch_size=mini_batch_size,
        ppo_epochs=ppo_epochs,
        init_kl_coef=init_kl_coef,
        target_kl=target_kl,
        adap_kl_ctrl=True,
        cliprange=0.2,
        vf_coef=0.1,
        gamma=1.0,
        lam=0.95,
        log_with="wandb",
    )

    dataset = load_dataset("Anthropic/hh-rlhf", split="train")
    dataset = dataset.map(extract_prompt)
    dataset = dataset.map(
        lambda x: tokenizer(x["query"], truncation=True, max_length=256),
        batched=True,
    )
    dataset.set_format(type="torch")

    ppo_trainer = PPOTrainer(
        config=config,
        model=policy_model,
        ref_model=ref_model,
        tokenizer=tokenizer,
        dataset=dataset,
    )

    generation_kwargs = {
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "top_p": 0.9,
        "do_sample": True,
        "pad_token_id": tokenizer.pad_token_id,
    }

    print("Starting PPO training loop...")
    for epoch in range(1):
        for batch in ppo_trainer.dataloader:
            query_tensors = batch["input_ids"]
            response_tensors = ppo_trainer.generate(query_tensors, **generation_kwargs)
            batch["response"] = tokenizer.batch_decode(
                response_tensors, skip_special_tokens=True
            )

            texts = [q + r for q, r in zip(batch["query"], batch["response"])]
            inputs = tokenizer(
                texts, return_tensors="pt", padding=True,
                truncation=True, max_length=512,
            )
            inputs = {k: v.to(reward_model.device) for k, v in inputs.items()}

            with torch.no_grad():
                rewards = reward_model(**inputs).logits.squeeze(-1)
            rewards = [torch.tensor(r.item()) for r in rewards]

            stats = ppo_trainer.step(query_tensors, response_tensors, rewards)
            ppo_trainer.log_stats(stats, batch, rewards)

    ppo_trainer.save_pretrained(output_dir)
    print(f"RLHF-aligned model saved to {output_dir}")


if __name__ == "__main__":
    print("RLHF Phase 3 — PPO Optimization")
    print("=" * 50)
    print("Common PPO training issues and fixes:")
    issues = [
        ("Reward not rising", "Reduce β, increase LR, check reward model quality"),
        ("KL explodes (>50)", "Increase β, reduce LR, use adaptive KL"),
        ("Mode collapse", "Increase entropy coef, reduce β, diversify prompts"),
        ("Reward hacking", "Re-evaluate reward model, limit length, use ensemble"),
        ("OOM", "Use QLoRA, reduce batch size, gradient checkpointing"),
    ]
    for problem, solution in issues:
        print(f"  [{problem}] → {solution}")
