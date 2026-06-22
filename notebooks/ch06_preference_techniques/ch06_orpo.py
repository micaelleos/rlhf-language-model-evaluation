"""
Chapter 6 — Section 6.2: ORPO Training (Odds Ratio Preference Optimization)
Book: RLHF and Language Model Evaluation

ORPO eliminates both the reference model AND the separate SFT phase.
Combines instruction fine-tuning and preference alignment in a single objective.

ORPO Loss = L_SFT + λ * L_OR

Dependencies: transformers, trl
"""

from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import ORPOTrainer, ORPOConfig
from datasets import load_dataset


def train_orpo(
    model_name: str = "meta-llama/Llama-3.1-8B",
    dataset_name: str = "HuggingFaceH4/ultrafeedback_binarized",
    output_dir: str = "./llama3-orpo",
    lambda_coef: float = 0.1,
    learning_rate: float = 8e-6,
    batch_size: int = 2,
    grad_accum: int = 8,
    num_epochs: int = 1,
    max_length: int = 1024,
    max_prompt_length: int = 512,
):
    """
    ORPO training: single-stage alignment from pretrained base model.

    ORPO Loss components:
        L_SFT = -E[(x,y_w)] [log π_θ(y_w | x)]          (cross-entropy on chosen)
        L_OR  = -E[(x,y_w,y_l)] [log σ(log OR(y_w|x) / OR(y_l|x))]

    Odds of a response:
        OR(y|x) = π_θ(y|x) / (1 - π_θ(y|x))

    Interpretation:
        - For y_w (chosen): we want OR(y_w) → ∞ (high probability)
        - For y_l (rejected): we want OR(y_l) → 0 (low probability)
        - No reference model needed: odds ratio is self-referential

    Key differences from DPO:
        - Starts from PRETRAINED base (not SFT model)
        - No frozen reference model needed (saves ~14GB for 7B)
        - SFT + alignment in one training run
        - Higher LR than DPO (because model starts further from target)

    Args:
        model_name:        Pretrained BASE model (not SFT)
        dataset_name:      Preference dataset with train_prefs/test_prefs
        output_dir:        Save directory
        lambda_coef:       λ weight for OR penalty vs SFT loss
        learning_rate:     LR (higher than DPO since model hasn't been SFT'd)
        batch_size:        Per-device batch size
        grad_accum:        Gradient accumulation
        num_epochs:        Training epochs
        max_length:        Max total sequence length
        max_prompt_length: Max prompt length
    """
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype="bfloat16",
        device_map="auto",
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token

    dataset = load_dataset(dataset_name)

    orpo_config = ORPOConfig(
        lambda_coef=lambda_coef,
        output_dir=output_dir,
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        num_train_epochs=num_epochs,
        bf16=True,
        max_length=max_length,
        max_prompt_length=max_prompt_length,
    )

    trainer = ORPOTrainer(
        model=model,
        args=orpo_config,
        train_dataset=dataset["train_prefs"],
        eval_dataset=dataset["test_prefs"],
        tokenizer=tokenizer,
    )

    trainer.train()
    trainer.save_model(f"{output_dir}-final")
    return trainer


ORPO_VS_DPO = {
    "Training stages":   {"DPO": "SFT first, then DPO",    "ORPO": "Single stage"},
    "Reference model":   {"DPO": "Required (frozen SFT)",  "ORPO": "Not required"},
    "Memory":           {"DPO": "2x model size",           "ORPO": "1x model size"},
    "Starting point":   {"DPO": "SFT model",               "ORPO": "Pretrained base"},
    "Quality":          {"DPO": "Slightly higher",          "ORPO": "Competitive, faster"},
    "Best for":         {"DPO": "SFT model exists",        "ORPO": "Fresh from pretrained"},
}

if __name__ == "__main__":
    print("ORPO vs DPO Comparison")
    print("=" * 60)
    print(f"{'Aspect':<20} {'DPO':<30} {'ORPO'}")
    print("-" * 60)
    for aspect, vals in ORPO_VS_DPO.items():
        print(f"{aspect:<20} {vals['DPO']:<30} {vals['ORPO']}")
    print("\nRecommendation:")
    print("  Use DPO when: you already have a good SFT model")
    print("  Use ORPO when: starting from scratch or need faster iteration")
