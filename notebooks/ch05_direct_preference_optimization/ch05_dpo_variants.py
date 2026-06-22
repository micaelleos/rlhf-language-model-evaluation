"""
Chapter 5 — Section 5.4: DPO Variant Comparison
Book: RLHF and Language Model Evaluation

Implements IPO, cDPO, and SimPO — variants of DPO that address
specific limitations: noisy labels, label noise, and verbosity bias.

Dependencies: torch, transformers, trl
"""

import torch
import torch.nn.functional as F
from dataclasses import dataclass


@dataclass
class PreferenceBatch:
    """Batch of preference data for DPO-family training."""
    prompt_ids: torch.Tensor          # [batch, seq_prompt]
    chosen_ids: torch.Tensor          # [batch, seq_response]
    rejected_ids: torch.Tensor        # [batch, seq_response]
    attention_mask_chosen: torch.Tensor
    attention_mask_rejected: torch.Tensor


def compute_log_probs(model, input_ids: torch.Tensor,
                      attention_mask: torch.Tensor,
                      prompt_len: int) -> torch.Tensor:
    """Compute sum of log-probs over response tokens only."""
    with torch.no_grad():
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    response_logits = logits[:, prompt_len - 1:-1, :]
    response_ids = input_ids[:, prompt_len:]
    log_probs = F.log_softmax(response_logits, dim=-1)
    token_lp = torch.gather(log_probs, 2, response_ids.unsqueeze(-1)).squeeze(-1)
    mask = attention_mask[:, prompt_len:]
    return (token_lp * mask).sum(dim=-1)  # [batch]


# --- DPO (baseline) ---

def dpo_loss(
    policy_model,
    ref_model,
    batch: PreferenceBatch,
    prompt_len: int,
    beta: float = 0.1,
) -> torch.Tensor:
    """
    Standard DPO loss (Rafailov et al., 2023).

    L_DPO = -E[ log σ( β*(log π_θ(y_w)/π_ref(y_w) - log π_θ(y_l)/π_ref(y_l)) ) ]

    Best for: clean preference data, standard alignment case.
    """
    pi_w = compute_log_probs(policy_model, batch.chosen_ids, batch.attention_mask_chosen, prompt_len)
    pi_l = compute_log_probs(policy_model, batch.rejected_ids, batch.attention_mask_rejected, prompt_len)
    with torch.no_grad():
        ref_w = compute_log_probs(ref_model, batch.chosen_ids, batch.attention_mask_chosen, prompt_len)
        ref_l = compute_log_probs(ref_model, batch.rejected_ids, batch.attention_mask_rejected, prompt_len)

    implicit_reward_w = beta * (pi_w - ref_w)
    implicit_reward_l = beta * (pi_l - ref_l)
    loss = -F.logsigmoid(implicit_reward_w - implicit_reward_l).mean()
    return loss


# --- IPO: Identity Preference Optimization ---

def ipo_loss(
    policy_model,
    ref_model,
    batch: PreferenceBatch,
    prompt_len: int,
    beta: float = 0.1,
) -> torch.Tensor:
    """
    IPO loss (Azar et al., 2023).

    L_IPO = E[ (log π_θ(y_w)/π_ref(y_w) - log π_θ(y_l)/π_ref(y_l) - 1/(2β))^2 ]

    Difference from DPO: uses L2 loss instead of log-sigmoid.
    Prevents gradient saturation when preferences are very confident.

    Best for: noisy preferences, low inter-annotator agreement.
    """
    pi_w = compute_log_probs(policy_model, batch.chosen_ids, batch.attention_mask_chosen, prompt_len)
    pi_l = compute_log_probs(policy_model, batch.rejected_ids, batch.attention_mask_rejected, prompt_len)
    with torch.no_grad():
        ref_w = compute_log_probs(ref_model, batch.chosen_ids, batch.attention_mask_chosen, prompt_len)
        ref_l = compute_log_probs(ref_model, batch.rejected_ids, batch.attention_mask_rejected, prompt_len)

    log_ratio_diff = (pi_w - ref_w) - (pi_l - ref_l)
    target_margin = 1.0 / (2 * beta)
    loss = ((log_ratio_diff - target_margin) ** 2).mean()
    return loss


# --- cDPO: Conservative DPO ---

def cdpo_loss(
    policy_model,
    ref_model,
    batch: PreferenceBatch,
    prompt_len: int,
    beta: float = 0.1,
    epsilon: float = 0.1,
) -> torch.Tensor:
    """
    Conservative DPO (cDPO) with label noise correction.

    L_cDPO = -E[ (1-ε)*log σ(r_w - r_l) + ε*log σ(r_l - r_w) ]

    Equivalent to label smoothing: ε is the estimated noise rate.
    Best for: datasets with known label noise, or weak annotator agreement.

    Args:
        epsilon: Estimated label noise rate (0 = standard DPO, 0.5 = no signal)
    """
    pi_w = compute_log_probs(policy_model, batch.chosen_ids, batch.attention_mask_chosen, prompt_len)
    pi_l = compute_log_probs(policy_model, batch.rejected_ids, batch.attention_mask_rejected, prompt_len)
    with torch.no_grad():
        ref_w = compute_log_probs(ref_model, batch.chosen_ids, batch.attention_mask_chosen, prompt_len)
        ref_l = compute_log_probs(ref_model, batch.rejected_ids, batch.attention_mask_rejected, prompt_len)

    r_w = beta * (pi_w - ref_w)
    r_l = beta * (pi_l - ref_l)

    loss = -(
        (1 - epsilon) * F.logsigmoid(r_w - r_l) +
        epsilon * F.logsigmoid(r_l - r_w)
    ).mean()
    return loss


# --- SimPO: Simple Preference Optimization ---

def simpo_loss(
    policy_model,
    batch: PreferenceBatch,
    prompt_len: int,
    beta: float = 2.5,
    gamma: float = 0.5,
) -> torch.Tensor:
    """
    SimPO (Meng et al., 2024) — no reference model required.

    L_SimPO = -E[ log σ( β/|y_w| * log π_θ(y_w|x)
                        - β/|y_l| * log π_θ(y_l|x) - γ ) ]

    Key differences from DPO:
        1. No reference model (saves ~14GB VRAM for 7B)
        2. Length normalization (β/|y|) addresses verbosity bias
        3. Target margin γ > 0 ensures a minimum reward gap

    Best for: memory-constrained settings, when verbosity is a concern.
    """
    pi_w = compute_log_probs(policy_model, batch.chosen_ids, batch.attention_mask_chosen, prompt_len)
    pi_l = compute_log_probs(policy_model, batch.rejected_ids, batch.attention_mask_rejected, prompt_len)

    # Length normalization
    len_w = batch.attention_mask_chosen[:, prompt_len:].sum(dim=-1).float()
    len_l = batch.attention_mask_rejected[:, prompt_len:].sum(dim=-1).float()
    norm_pi_w = pi_w / len_w
    norm_pi_l = pi_l / len_l

    loss = -F.logsigmoid(beta * norm_pi_w - beta * norm_pi_l - gamma).mean()
    return loss


VARIANT_SUMMARY = {
    "DPO":   {"ref_model": True,  "loss": "Binary CE",     "best_for": "Clean preference data"},
    "IPO":   {"ref_model": True,  "loss": "L2",            "best_for": "Noisy preferences"},
    "cDPO":  {"ref_model": True,  "loss": "Smoothed BCE",  "best_for": "Known label noise"},
    "SimPO": {"ref_model": False, "loss": "Normalized BCE","best_for": "Memory efficiency, verbosity"},
}

if __name__ == "__main__":
    print("DPO Variant Comparison")
    print("=" * 60)
    print(f"{'Method':<8} {'Ref Model':<12} {'Loss Type':<18} {'Best For'}")
    print("-" * 60)
    for method, info in VARIANT_SUMMARY.items():
        ref = "Required" if info["ref_model"] else "Not needed"
        print(f"{method:<8} {ref:<12} {info['loss']:<18} {info['best_for']}")
    print("\nNote: ORPO combines SFT + OR penalty (see ch06_orpo.py)")
