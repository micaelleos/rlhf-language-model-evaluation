"""
Chapter 4 — Section 4.2: AdamW Optimizer Analysis for RLHF
Book: RLHF and Language Model Evaluation

Demonstrates AdamW optimizer behavior and compares it to Adam.
Covers learning rate schedules (warmup + cosine decay) critical for RLHF stability.

Dependencies: torch, matplotlib, numpy
"""

import torch
import torch.nn as nn
import numpy as np
import math
from typing import Callable


# --- AdamW vs Adam update rule comparison ---

def adam_update(grad, m, v, t, lr, beta1=0.9, beta2=0.999, eps=1e-8):
    """
    Standard Adam update.
    Note: weight decay is applied to the adapted gradient (coupled decay).

    m_t = β1*m_{t-1} + (1-β1)*∇L
    v_t = β2*v_{t-1} + (1-β2)*(∇L)^2
    θ   = θ - lr / (sqrt(v̂_t) + ε) * m̂_t
    """
    m = beta1 * m + (1 - beta1) * grad
    v = beta2 * v + (1 - beta2) * grad ** 2
    m_hat = m / (1 - beta1 ** t)
    v_hat = v / (1 - beta2 ** t)
    update = lr * m_hat / (np.sqrt(v_hat) + eps)
    return update, m, v


def adamw_update(param, grad, m, v, t, lr, weight_decay=0.01,
                 beta1=0.9, beta2=0.999, eps=1e-8):
    """
    AdamW update (Loshchilov & Hutter, 2019).
    Weight decay is DECOUPLED from the adaptive LR — applied directly to param.

    θ = θ - lr/sqrt(v̂_t) * m̂_t - lr*λ*θ
        ^^^^^^^^^^^^^^^^^^^^^^^^^   ^^^^^^^
        adaptive gradient step      decoupled weight decay

    Why this matters for transformers: in Adam, weight decay interacts with
    the adaptive scaling, causing inconsistent regularization across parameters.
    AdamW applies uniform regularization proportional to parameter magnitude.
    """
    m = beta1 * m + (1 - beta1) * grad
    v = beta2 * v + (1 - beta2) * grad ** 2
    m_hat = m / (1 - beta1 ** t)
    v_hat = v / (1 - beta2 ** t)
    adaptive_step = lr * m_hat / (np.sqrt(v_hat) + eps)
    decay_step = lr * weight_decay * param
    update = adaptive_step + decay_step
    return update, m, v


# --- Learning rate schedules ---

def linear_warmup_cosine_decay(
    step: int,
    warmup_steps: int,
    total_steps: int,
    min_lr: float = 0.0,
    max_lr: float = 1.0,
) -> float:
    """
    Learning rate schedule used in most RLHF training.

    Phase 1 (warmup):  LR increases linearly from 0 to max_lr
    Phase 2 (decay):   LR follows cosine from max_lr to min_lr

    η_t = min_lr + 0.5*(max_lr - min_lr) * (1 + cos(π*t/T))
    """
    if step < warmup_steps:
        return max_lr * step / max(warmup_steps, 1)
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))


def get_rlhf_lr_schedule(optimizer, warmup_steps: int, total_steps: int):
    """Returns a LambdaLR scheduler for RLHF training."""
    from torch.optim.lr_scheduler import LambdaLR

    def lr_lambda(step):
        return linear_warmup_cosine_decay(
            step, warmup_steps, total_steps,
            min_lr=0.0, max_lr=1.0,
        )

    return LambdaLR(optimizer, lr_lambda)


# --- Recommended RLHF optimizer configurations ---

RLHF_OPTIMIZER_CONFIGS = {
    "sft": {
        "lr": 2e-5,
        "weight_decay": 0.01,
        "warmup_ratio": 0.05,
        "schedule": "cosine",
        "note": "Standard SFT: 1e-5 to 5e-5",
    },
    "reward_model": {
        "lr": 1.5e-5,
        "weight_decay": 0.01,
        "warmup_ratio": 0.03,
        "schedule": "linear",
        "note": "RM training: 1e-5 to 2e-5",
    },
    "ppo": {
        "lr": 1e-6,
        "weight_decay": 0.0,
        "warmup_ratio": 0.01,
        "schedule": "constant",
        "note": "PPO: 10-100x lower than SFT. Very sensitive!",
    },
}


def create_rlhf_optimizer(
    model: nn.Module,
    phase: str = "sft",
    lr_override: float = None,
) -> torch.optim.Optimizer:
    """
    Creates AdamW optimizer with RLHF-appropriate settings.

    Standard practice: separate weight decay groups —
    no decay for bias and LayerNorm parameters.
    """
    config = RLHF_OPTIMIZER_CONFIGS[phase]
    lr = lr_override or config["lr"]

    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "bias" in name or "layernorm" in name.lower() or "layer_norm" in name.lower():
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    optimizer_groups = [
        {"params": decay_params, "weight_decay": config["weight_decay"]},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]

    return torch.optim.AdamW(
        optimizer_groups,
        lr=lr,
        betas=(0.9, 0.999),
        eps=1e-8,
    )


if __name__ == "__main__":
    print("AdamW Optimizer Analysis for RLHF")
    print("=" * 50)
    print("\nKey insight: AdamW decouples weight decay from adaptive LR.")
    print("  Adam:  θ ← θ - lr/sqrt(v̂) * m̂   (weight decay coupled to adaptive step)")
    print("  AdamW: θ ← θ - lr/sqrt(v̂) * m̂ - lr*λ*θ  (decoupled)")
    print("\nRecommended LRs per RLHF phase:")
    for phase, cfg in RLHF_OPTIMIZER_CONFIGS.items():
        print(f"  {phase:15s}: lr={cfg['lr']:.0e}  ({cfg['note']})")

    print("\nLR schedule: warmup steps prevent early instability.")
    steps = [0, 25, 50, 75, 100, 200, 500, 1000]
    for s in steps:
        lr = linear_warmup_cosine_decay(s, warmup_steps=50, total_steps=1000, max_lr=2e-5)
        print(f"  Step {s:4d}: lr = {lr:.2e}")
