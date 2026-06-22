"""
Chapter 1 — Section 1.4: KL Divergence Monitoring
Book: RLHF and Language Model Evaluation

Computes token-level KL divergence between policy and reference model,
plus adaptive KL controller (InstructGPT method).

Dependencies: torch
"""

import torch
import torch.nn.functional as F


def compute_kl_divergence(
    policy_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    attention_mask: torch.Tensor,
) -> dict:
    """
    Computes KL(π_θ || π_ref) token by token.

    Args:
        policy_logits:  [batch, seq_len, vocab_size]
        ref_logits:     [batch, seq_len, vocab_size]
        attention_mask: [batch, seq_len] — 1 for real tokens, 0 for padding

    Returns:
        dict with kl_per_token, kl_per_sequence, kl_mean
    """
    policy_log_probs = F.log_softmax(policy_logits, dim=-1)
    ref_log_probs = F.log_softmax(ref_logits, dim=-1)
    policy_probs = torch.exp(policy_log_probs)

    # Per-token KL: Σ_v π_θ(v) * [log π_θ(v) − log π_ref(v)]
    kl_per_token = (policy_probs * (policy_log_probs - ref_log_probs)).sum(dim=-1)
    kl_per_token = kl_per_token * attention_mask

    kl_per_sequence = kl_per_token.sum(dim=-1)
    num_tokens = attention_mask.sum(dim=-1)
    kl_mean = (kl_per_sequence / num_tokens).mean()

    return {
        "kl_per_token": kl_per_token,
        "kl_per_sequence": kl_per_sequence,
        "kl_mean": kl_mean,
    }


def adaptive_kl_controller(
    current_kl: float,
    target_kl: float,
    current_beta: float,
    adaptation_rate: float = 0.1,
) -> float:
    """
    Adaptive KL controller (InstructGPT method).
    Adjusts β to keep KL(π_θ || π_ref) near the target.

    Rule:
        β ← β / (1 + α)   if KL < target / 1.5   (KL too low → relax)
        β ← β * (1 + α)   if KL > target * 1.5   (KL too high → tighten)
        β ← β             otherwise

    Args:
        current_kl:      Current observed KL divergence
        target_kl:       Target KL divergence (e.g., 6.0)
        current_beta:    Current β coefficient
        adaptation_rate: α — step size for adjustment (default 0.1)

    Returns:
        Updated β
    """
    if current_kl < target_kl / 1.5:
        new_beta = current_beta / (1 + adaptation_rate)
    elif current_kl > target_kl * 1.5:
        new_beta = current_beta * (1 + adaptation_rate)
    else:
        new_beta = current_beta
    return new_beta


class KLMonitor:
    """Tracks KL divergence over training and adapts β automatically."""

    def __init__(self, target_kl: float = 6.0, initial_beta: float = 0.02,
                 adaptation_rate: float = 0.1):
        self.target_kl = target_kl
        self.beta = initial_beta
        self.adaptation_rate = adaptation_rate
        self.history: list[dict] = []

    def update(self, current_kl: float, step: int) -> float:
        """Update β based on current KL. Returns new β."""
        new_beta = adaptive_kl_controller(
            current_kl, self.target_kl, self.beta, self.adaptation_rate
        )
        self.history.append({"step": step, "kl": current_kl, "beta": new_beta})
        self.beta = new_beta
        return new_beta

    def summary(self) -> dict:
        if not self.history:
            return {}
        kls = [h["kl"] for h in self.history]
        return {
            "steps": len(self.history),
            "final_beta": self.beta,
            "mean_kl": sum(kls) / len(kls),
            "max_kl": max(kls),
            "min_kl": min(kls),
        }


if __name__ == "__main__":
    monitor = KLMonitor(target_kl=6.0, initial_beta=0.02)

    # Simulate training steps with varying KL
    import math
    for step in range(20):
        simulated_kl = 3.0 + 5.0 * math.sin(step / 5)
        new_beta = monitor.update(simulated_kl, step)
        print(f"Step {step:2d} | KL={simulated_kl:.2f} | β={new_beta:.4f}")

    print("\nSummary:", monitor.summary())
