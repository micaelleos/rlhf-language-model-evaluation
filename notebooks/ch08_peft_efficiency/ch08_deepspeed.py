"""
Chapter 8 — Section 8.3: DeepSpeed ZeRO Configuration
Book: RLHF and Language Model Evaluation

DeepSpeed ZeRO (Zero Redundancy Optimizer) partitions model states across GPUs
to eliminate redundancy. Each stage progressively removes more redundancy.

ZeRO Stages:
  Stage 1: Optimizer state partitioned (4x memory reduction)
  Stage 2: + Gradient partitioned (8x memory reduction)
  Stage 3: + Parameter partitioned (scales to arbitrary model sizes)

Dependencies: deepspeed, transformers, accelerate
"""

import json
import os


# --- ZeRO-2 Configuration (recommended for RLHF training) ---

DEEPSPEED_ZERO2_CONFIG = {
    "zero_optimization": {
        "stage": 2,
        "offload_optimizer": {
            "device": "none"
        },
        "allgather_partitions": True,
        "allgather_bucket_size": 2e8,
        "reduce_scatter": True,
        "reduce_bucket_size": 2e8,
        "overlap_comm": True,
        "contiguous_gradients": True
    },
    "fp16": {
        "enabled": False
    },
    "bf16": {
        "enabled": True
    },
    "gradient_clipping": 1.0,
    "train_batch_size": "auto",
    "train_micro_batch_size_per_gpu": "auto",
    "gradient_accumulation_steps": "auto",
    "steps_per_print": 50
}


# --- ZeRO-3 Configuration (for very large models, 70B+) ---

DEEPSPEED_ZERO3_CONFIG = {
    "zero_optimization": {
        "stage": 3,
        "offload_optimizer": {
            "device": "cpu",
            "pin_memory": True
        },
        "offload_param": {
            "device": "cpu",
            "pin_memory": True
        },
        "overlap_comm": True,
        "contiguous_gradients": True,
        "sub_group_size": 1e9,
        "reduce_bucket_size": "auto",
        "stage3_prefetch_bucket_size": "auto",
        "stage3_param_persistence_threshold": "auto",
        "stage3_max_live_parameters": 1e9,
        "stage3_max_reuse_distance": 1e9,
        "gather_16bit_weights_on_model_save": True
    },
    "bf16": {
        "enabled": True
    },
    "gradient_clipping": 1.0,
    "train_batch_size": "auto",
    "train_micro_batch_size_per_gpu": "auto",
    "gradient_accumulation_steps": "auto"
}


# --- CPU Offload Configuration (when GPU memory is very limited) ---

DEEPSPEED_ZERO2_CPU_OFFLOAD = {
    "zero_optimization": {
        "stage": 2,
        "offload_optimizer": {
            "device": "cpu",
            "pin_memory": True,
            "fast_init": False
        },
        "allgather_partitions": True,
        "reduce_scatter": True,
        "overlap_comm": True,
        "contiguous_gradients": True
    },
    "bf16": {"enabled": True},
    "gradient_clipping": 1.0,
    "train_batch_size": "auto",
    "train_micro_batch_size_per_gpu": "auto",
    "gradient_accumulation_steps": "auto"
}


def save_deepspeed_config(config: dict, path: str = "ds_config.json"):
    """Save a DeepSpeed config dict to JSON file."""
    with open(path, "w") as f:
        json.dump(config, f, indent=2)
    print(f"DeepSpeed config saved to {path}")


def get_training_args_with_deepspeed(
    output_dir: str,
    ds_config_path: str,
    per_device_batch_size: int = 2,
    gradient_accumulation: int = 8,
    learning_rate: float = 1e-5,
    num_epochs: int = 1,
    use_bf16: bool = True,
):
    """
    Returns HuggingFace TrainingArguments configured for DeepSpeed.

    Usage:
        config_path = "configs/deepspeed_zero2.json"
        save_deepspeed_config(DEEPSPEED_ZERO2_CONFIG, config_path)
        args = get_training_args_with_deepspeed(output_dir, config_path)
        trainer = Trainer(model=model, args=args, ...)
        trainer.train()
    """
    from transformers import TrainingArguments
    return TrainingArguments(
        output_dir=output_dir,
        deepspeed=ds_config_path,
        per_device_train_batch_size=per_device_batch_size,
        gradient_accumulation_steps=gradient_accumulation,
        learning_rate=learning_rate,
        num_train_epochs=num_epochs,
        bf16=use_bf16,
        fp16=not use_bf16,
        logging_steps=10,
        save_strategy="epoch",
    )


ZERO_STAGE_COMPARISON = {
    "ZeRO-1": {
        "partitions": "Optimizer states",
        "memory_reduction": "~4x",
        "communication_overhead": "Low",
        "best_for": "8-16 GPU runs, models up to 30B",
    },
    "ZeRO-2": {
        "partitions": "Optimizer states + Gradients",
        "memory_reduction": "~8x",
        "communication_overhead": "Medium",
        "best_for": "4-8 GPU runs, models up to 70B",
    },
    "ZeRO-3": {
        "partitions": "Optimizer + Gradients + Parameters",
        "memory_reduction": ">10x (+ CPU offload)",
        "communication_overhead": "High (all-gather on forward pass)",
        "best_for": "1-4 GPUs, 70B+ models, CPU offload",
    },
}

if __name__ == "__main__":
    print("DeepSpeed ZeRO Configuration")
    print("=" * 60)
    print(f"\n{'Stage':<12} {'Partitions':<35} {'Reduction':<12} {'Best For'}")
    print("-" * 90)
    for stage, info in ZERO_STAGE_COMPARISON.items():
        print(f"{stage:<12} {info['partitions']:<35} {info['memory_reduction']:<12} {info['best_for']}")
    print("\nSaving configs...")
    os.makedirs("../../configs", exist_ok=True)
    save_deepspeed_config(DEEPSPEED_ZERO2_CONFIG, "../../configs/deepspeed_zero2.json")
    save_deepspeed_config(DEEPSPEED_ZERO3_CONFIG, "../../configs/deepspeed_zero3.json")
    print("\nUsage with HuggingFace:")
    print('  torchrun --nproc_per_node=4 train.py --deepspeed configs/deepspeed_zero2.json')
