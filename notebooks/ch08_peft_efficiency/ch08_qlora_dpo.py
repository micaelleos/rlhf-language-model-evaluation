"""
Chapter 8 — Section 8.1: QLoRA + LoRA Configuration for RLHF
Book: RLHF and Language Model Evaluation

Implements efficient fine-tuning configuration for alignment training.
QLoRA: 4-bit NF4 quantization + LoRA adapters → 70% VRAM reduction.

Memory savings (7B model):
  Full FP16:   ~28GB (weights) + optimizer + gradients
  QLoRA:        ~6GB (4-bit weights) + ~1GB (LoRA adapters)
  Total saving: ~65-70% VRAM reduction

Dependencies: torch, transformers, peft, bitsandbytes
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType,
    PeftModel,
)


def get_qlora_config(
    r: int = 64,
    lora_alpha: int = 128,
    lora_dropout: float = 0.05,
    task: str = "CAUSAL_LM",
    use_rslora: bool = False,
    target_all_linear: bool = True,
) -> LoraConfig:
    """
    LoRA configuration for alignment training.

    Key parameters:
        r (rank): Controls expressiveness and memory.
            - SFT:  r=16-32 (simple alignment)
            - DPO:  r=64 (needs to capture preference nuances)
            - RLHF: r=8-16 (conservative, PPO already unstable)

        lora_alpha: Scaling factor for LoRA weights.
            - Common: alpha = 2*r (e.g., r=64, alpha=128)
            - The effective learning rate for LoRA weights is lr*(alpha/r)
            - Higher alpha → larger effective updates

        use_rslora: Rank-Stabilized LoRA (Kalajdzievski, 2023).
            - Scales by 1/sqrt(r) instead of 1/r
            - More stable at high ranks (r > 32)

    Args:
        r:                  LoRA rank
        lora_alpha:         LoRA scaling factor
        lora_dropout:       Dropout probability for LoRA layers
        task:               Task type ("CAUSAL_LM" or "SEQ_CLS")
        use_rslora:         Use rank-stabilized LoRA scaling
        target_all_linear:  Target all linear layers (else only QKV)
    """
    if target_all_linear:
        target_modules = [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ]
    else:
        target_modules = ["q_proj", "v_proj"]

    return LoraConfig(
        task_type=TaskType[task],
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
        bias="none",
        use_rslora=use_rslora,
    )


def load_qlora_model(
    model_name: str,
    lora_config: LoraConfig = None,
    compute_dtype: torch.dtype = torch.bfloat16,
    use_double_quant: bool = True,
) -> tuple:
    """
    Load model with QLoRA (4-bit NF4 quantization + LoRA).

    QLoRA quantization scheme:
        - NF4: Normal Float 4-bit, optimally distributed for Gaussian weights
        - Double quantization: also quantizes the quantization constants
          → saves additional 0.37 bits per parameter

    Args:
        model_name:       HuggingFace model identifier
        lora_config:      LoRA configuration (uses defaults if None)
        compute_dtype:    Computation dtype (bfloat16 recommended)
        use_double_quant: Enable double quantization for extra savings

    Returns:
        (model, tokenizer)
    """
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=use_double_quant,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model = prepare_model_for_kbit_training(model)

    if lora_config is None:
        lora_config = get_qlora_config()
    model = get_peft_model(model, lora_config)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer


def merge_and_save_lora(
    base_model_name: str,
    lora_adapter_path: str,
    output_path: str,
):
    """
    Merge LoRA adapters into base model and save as standalone model.

    After training, merge weights for efficient inference:
        W' = W_base + (alpha/r) * B*A
    Result: standard model, no PEFT overhead during inference.
    """
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base_model, lora_adapter_path)
    merged_model = model.merge_and_unload()
    merged_model.save_pretrained(output_path)
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    tokenizer.save_pretrained(output_path)
    print(f"Merged model saved to {output_path}")
    return merged_model


LORA_CONFIGS_BY_PHASE = {
    "sft": {
        "r": 16, "alpha": 32,
        "note": "Phase 1: conservative rank, model just needs to learn format",
    },
    "reward_model": {
        "r": 16, "alpha": 32,
        "note": "Phase 2: sequence classification head, low rank sufficient",
    },
    "dpo": {
        "r": 64, "alpha": 128,
        "note": "DPO: higher rank captures preference nuances",
    },
    "ppo": {
        "r": 8, "alpha": 16,
        "note": "PPO: conservative, instability from RL requires smaller updates",
    },
}

if __name__ == "__main__":
    print("QLoRA Configuration for RLHF")
    print("=" * 50)
    print("\nMemory estimates (7B model):")
    print("  Full FP32:  ~112GB  (too large for a single GPU)")
    print("  Full BF16:   ~14GB  (needs A100)")
    print("  QLoRA:        ~5-7GB (fits on RTX 3090/4090)")
    print("\nLoRA rank recommendations by phase:")
    print(f"{'Phase':<20} {'r':<5} {'alpha':<8} {'Note'}")
    print("-" * 60)
    for phase, cfg in LORA_CONFIGS_BY_PHASE.items():
        print(f"{phase:<20} {cfg['r']:<5} {cfg['alpha']:<8} {cfg['note']}")
