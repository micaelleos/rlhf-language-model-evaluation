"""
Chapter 6 — Section 6.1: Kahneman-Tversky Optimization (KTO)
Book: RLHF and Language Model Evaluation

KTO trains on unpaired binary feedback (thumbs up / thumbs down),
making it practical when pairwise preference collection is expensive.
Grounded in Prospect Theory: humans weight losses more than equivalent gains.

Dependencies: transformers, trl, peft
"""

from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import KTOTrainer, KTOConfig
from datasets import Dataset


def prepare_kto_dataset(examples: list[dict]) -> Dataset:
    """
    Prepare KTO dataset.

    Expected format per example:
        {"prompt": str, "completion": str, "label": bool}
        label = True  → desirable (thumbs up)
        label = False → undesirable (thumbs down)

    Unlike DPO, pairs are NOT required — any binary signal works.
    """
    return Dataset.from_list(examples)


def train_kto(
    model_name: str = "meta-llama/Llama-3.1-8B-sft",
    train_data: list[dict] = None,
    output_dir: str = "./llama3-kto",
    beta: float = 0.1,
    desirable_weight: float = 1.0,
    undesirable_weight: float = 1.0,
    learning_rate: float = 5e-7,
    batch_size: int = 8,
    num_epochs: int = 1,
    max_length: int = 1024,
):
    """
    KTO training pipeline.

    KTO Loss:
        L_KTO = E_{x,y,z} [ w(x,y) * (1 - σ(r̂_θ(x,y) - z_0)) ]

    where:
        r̂_θ(x,y) = β * log(π_θ(y|x) / π_ref(y|x))   implicit reward
        z_0       = E_{x'} [KL(π_θ(·|x') || π_ref(·|x'))]  reference point

        w(x,y) = λ_D / (1 - σ(...))   for desirable examples
               = λ_U / σ(...)         for undesirable examples

    Prospect Theory connection:
        Loss aversion (λ_U > λ_D typically) reflects that
        pushing the model away from bad responses matters more
        than pulling it toward good ones.

    Args:
        model_name:         SFT model to align
        train_data:         List of {"prompt", "completion", "label"} dicts
        output_dir:         Save directory
        beta:               KL penalty coefficient
        desirable_weight:   λ_D — importance weight for thumbs-up examples
        undesirable_weight: λ_U — importance weight for thumbs-down examples
        learning_rate:      AdamW LR
        batch_size:         Per-device batch size
        num_epochs:         Training epochs
        max_length:         Max token length
    """
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype="bfloat16", device_map="auto"
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token

    if train_data is None:
        train_data = [
            {"prompt": "What is RLHF?",
             "completion": "RLHF stands for Reinforcement Learning from Human Feedback...",
             "label": True},
            {"prompt": "What is RLHF?",
             "completion": "I don't know.",
             "label": False},
        ]

    dataset = prepare_kto_dataset(train_data)

    kto_config = KTOConfig(
        beta=beta,
        desirable_weight=desirable_weight,
        undesirable_weight=undesirable_weight,
        output_dir=output_dir,
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        num_train_epochs=num_epochs,
        bf16=True,
        max_length=max_length,
        max_prompt_length=max_length // 2,
    )

    trainer = KTOTrainer(
        model=model,
        args=kto_config,
        train_dataset=dataset,
        tokenizer=tokenizer,
    )

    trainer.train()
    trainer.save_model(f"{output_dir}-final")
    return trainer


if __name__ == "__main__":
    print("KTO Training — Kahneman-Tversky Optimization")
    print("=" * 50)
    print("\nKey advantage: works with unpaired binary feedback.")
    print("  DPO requires: (prompt, chosen, rejected) — paired comparison")
    print("  KTO requires: (prompt, completion, thumbs_up/down) — binary signal")
    print("\nProspect Theory insight:")
    print("  Humans feel losses ~2x more strongly than equivalent gains.")
    print("  KTO captures this via asymmetric weights λ_D and λ_U.")
    print("\nWhen to use KTO:")
    print("  - Natural user feedback (likes/dislikes)")
    print("  - Binary annotations without explicit comparisons")
    print("  - Supplementing DPO with additional signal from user interactions")
