"""
Chapter 2 — Section 2.2: Reward Model Training
Book: RLHF and Language Model Evaluation

Trains a reward model using TRL's RewardTrainer on preference pair data.
Architecture: LLM base + linear regression head (num_labels=1).

Dependencies: transformers, trl, datasets, peft
"""

from transformers import AutoModelForSequenceClassification, AutoTokenizer
from trl import RewardTrainer, RewardConfig
from datasets import load_dataset
from peft import LoraConfig, TaskType


class RewardModel:
    """
    LLM-based reward model with scalar regression head.
    Uses AutoModelForSequenceClassification with num_labels=1.
    """

    def __init__(self, model_name: str = "meta-llama/Llama-3.1-8B"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=1,
            torch_dtype="bfloat16",
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.model.config.pad_token_id = self.tokenizer.eos_token_id

    def forward(self, input_ids, attention_mask):
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.logits.squeeze(-1)  # [batch_size]


def train_reward_model(
    model_name: str = "meta-llama/Llama-3.1-8B",
    dataset_name: str = "argilla/ultrafeedback-binarized-preferences-cleaned",
    output_dir: str = "./reward_model_output",
    lora_r: int = 16,
    lora_alpha: int = 32,
    learning_rate: float = 1.5e-5,
    num_epochs: int = 1,
    batch_size: int = 4,
    grad_accum: int = 8,
    max_length: int = 1024,
):
    """
    Full reward model training pipeline with LoRA.

    The Bradley-Terry loss used:
        L(φ) = -E[(x,y_w,y_l)] [ log σ(r_φ(x,y_w) - r_φ(x,y_l)) ]

    Args:
        model_name:   HuggingFace model ID (must be same family as policy)
        dataset_name: Preference dataset with 'instruction', 'chosen', 'rejected'
        output_dir:   Where to save checkpoints
        lora_r:       LoRA rank
        lora_alpha:   LoRA scaling
        learning_rate: Optimizer LR
        num_epochs:   Training epochs
        batch_size:   Per-device batch size
        grad_accum:   Gradient accumulation steps
        max_length:   Max token length per sequence
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=1,
        torch_dtype="bfloat16",
        device_map="auto",
    )
    model.config.pad_token_id = tokenizer.eos_token_id

    peft_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
    )

    dataset = load_dataset(dataset_name)

    def preprocess(examples):
        formatted = []
        for prompt, chosen, rejected in zip(
            examples["instruction"],
            examples["chosen"],
            examples["rejected"],
        ):
            formatted.append({
                "input_ids_chosen": tokenizer(
                    f"### Instruction:\n{prompt}\n\n### Response:\n{chosen}",
                    truncation=True, max_length=max_length,
                )["input_ids"],
                "input_ids_rejected": tokenizer(
                    f"### Instruction:\n{prompt}\n\n### Response:\n{rejected}",
                    truncation=True, max_length=max_length,
                )["input_ids"],
            })
        return formatted

    training_config = RewardConfig(
        output_dir=output_dir,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=learning_rate,
        num_train_epochs=num_epochs,
        bf16=True,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=200,
        save_strategy="steps",
        save_steps=500,
        max_length=max_length,
        remove_unused_columns=False,
    )

    trainer = RewardTrainer(
        model=model,
        tokenizer=tokenizer,
        args=training_config,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        peft_config=peft_config,
    )

    trainer.train()
    trainer.save_model(f"{output_dir}_final")
    print(f"Reward model saved to {output_dir}_final")
    return trainer


if __name__ == "__main__":
    print("Reward Model Training")
    print("=" * 50)
    print("Architecture: LLM base + Linear(hidden_dim, 1)")
    print("Loss: Bradley-Terry (binary cross-entropy over reward differences)")
    print("Minimum recommended:")
    print("  - Base model: 7B+ parameters")
    print("  - Dataset:    10k+ preference pairs")
    print("  - Val accuracy target: >70% (random = 50%)")
    print("\nTo train: call train_reward_model() with your model and dataset.")
