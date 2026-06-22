"""
Chapter 2 — Section 2.3: Reward Model Evaluation
Book: RLHF and Language Model Evaluation

Evaluates a trained reward model on preference data.
Primary metric: preference accuracy = P(r(y_w) > r(y_l)).

Dependencies: torch, numpy, sklearn
"""

import torch
import numpy as np
from sklearn.metrics import accuracy_score


@torch.no_grad()
def evaluate_reward_model(
    reward_model,
    tokenizer,
    eval_dataset,
    device: str = "cuda",
) -> dict:
    """
    Evaluates reward model on a preference dataset.

    Metrics:
        accuracy:              P(r(y_w) > r(y_l))
        reward_margin_mean:    E[r(y_w) - r(y_l)]
        reward_margin_std:     Std of reward margins
        chosen_reward_mean:    Mean score for chosen responses
        rejected_reward_mean:  Mean score for rejected responses
        fraction_correct_margin_gt_1: Fraction with margin > 1.0

    Args:
        reward_model: Model with .logits output (AutoModelForSequenceClassification)
        tokenizer:    Corresponding tokenizer
        eval_dataset: Iterable of {"chosen": str, "rejected": str}
        device:       "cuda" or "cpu"

    Returns:
        dict of evaluation metrics
    """
    reward_model.to(device)
    reward_model.eval()

    chosen_rewards = []
    rejected_rewards = []
    correct = 0
    total = 0

    for example in eval_dataset:
        chosen_inputs = tokenizer(
            example["chosen"],
            return_tensors="pt",
            truncation=True,
            max_length=1024,
        ).to(device)
        rejected_inputs = tokenizer(
            example["rejected"],
            return_tensors="pt",
            truncation=True,
            max_length=1024,
        ).to(device)

        r_chosen = reward_model(**chosen_inputs).logits.item()
        r_rejected = reward_model(**rejected_inputs).logits.item()

        chosen_rewards.append(r_chosen)
        rejected_rewards.append(r_rejected)

        if r_chosen > r_rejected:
            correct += 1
        total += 1

    chosen_rewards = np.array(chosen_rewards)
    rejected_rewards = np.array(rejected_rewards)
    margins = chosen_rewards - rejected_rewards

    return {
        "accuracy": correct / total,
        "reward_margin_mean": float(margins.mean()),
        "reward_margin_std": float(margins.std()),
        "chosen_reward_mean": float(chosen_rewards.mean()),
        "rejected_reward_mean": float(rejected_rewards.mean()),
        "fraction_correct_margin_gt_1": float((margins > 1.0).mean()),
        "total_examples": total,
    }


def check_overoptimization(reward_scores: list[float], gold_scores: list[float]) -> dict:
    """
    Detects reward overoptimization: proxy reward increases while gold reward decreases.

    The overoptimization curve (Gao et al., 2023):
        R_gold(d) ≈ α*sqrt(d) - β*d   where d = KL(π || π_ref)

    Args:
        reward_scores: Proxy reward values over training
        gold_scores:   Gold reward values (from stronger model) over training

    Returns:
        dict with correlation and peak detection
    """
    if len(reward_scores) != len(gold_scores):
        raise ValueError("reward_scores and gold_scores must have equal length")

    proxy = np.array(reward_scores)
    gold = np.array(gold_scores)

    correlation = float(np.corrcoef(proxy, gold)[0, 1])

    # Find peak gold reward
    peak_idx = int(np.argmax(gold))
    peak_proxy = float(proxy[peak_idx])
    peak_gold = float(gold[peak_idx])

    # Check if gold degrades after peak
    post_peak_gold = gold[peak_idx:]
    degrading = bool(len(post_peak_gold) > 1 and post_peak_gold[-1] < post_peak_gold[0])

    return {
        "proxy_gold_correlation": correlation,
        "peak_step": peak_idx,
        "peak_proxy_reward": peak_proxy,
        "peak_gold_reward": peak_gold,
        "gold_degrading_after_peak": degrading,
        "overoptimization_detected": degrading and correlation < 0.5,
    }


if __name__ == "__main__":
    print("Reward Model Evaluation Metrics:")
    print("  Accuracy:        P(r(y_w) > r(y_l))  — primary metric (target > 70%)")
    print("  Reward Margin:   E[r(y_w) - r(y_l)]  — separation quality")
    print("  Kendall Tau:     Ranking correlation with human ranking")
    print("  Calibration:     P(y_w > y_l | Δr = δ) ≈ σ(δ)")
    print("\nOveroptimization risk: monitor gold reward via stronger model during PPO.")
