"""
Chapter 1 — Section 1.3: PPO Training Loop for LLM Alignment
Book: RLHF and Language Model Evaluation

Implements a minimal but complete PPO step for text generation,
including KL penalty, GAE advantage estimation, and clipped objective.

Dependencies: torch
"""

import torch
import torch.nn.functional as F


def reinforce_loss(model, prompts, responses, rewards, gamma=1.0):
    """
    Computes the REINFORCE loss for a batch of (prompt, response, reward).

    Args:
        model: Language model (policy)
        prompts: Tokenized prompt input_ids [batch, seq_prompt]
        responses: Tokenized response input_ids [batch, seq_response]
        rewards: Scalar reward tensors [batch]
        gamma: Discount factor
    """
    full_sequences = torch.cat([prompts, responses], dim=1)
    logits = model(full_sequences).logits
    response_logits = logits[:, prompts.shape[1] - 1:-1, :]
    log_probs = F.log_softmax(response_logits, dim=-1)
    token_log_probs = torch.gather(
        log_probs, 2, responses.unsqueeze(-1)
    ).squeeze(-1)

    T = responses.shape[1]
    discount = torch.tensor([gamma ** t for t in range(T)], device=rewards.device)
    loss = -(token_log_probs * discount.unsqueeze(0) * rewards.unsqueeze(1)).mean()
    return loss


def ppo_step(
    policy_model,
    ref_model,
    value_model,
    reward_model,
    prompts,
    old_log_probs,
    old_values,
    responses,
    rewards,
    clip_epsilon=0.2,
    gamma=1.0,
    lam=0.95,
    kl_coef=0.1,
    value_clip=0.2,
):
    """
    Executes one PPO step for LLM alignment.

    Args:
        policy_model: π_θ — model being trained
        ref_model:    π_ref — reference model (frozen SFT)
        value_model:  V_ψ — critic
        reward_model: r_φ — reward model (unused here, reward passed directly)
        prompts:      Tokenized prompts [batch, seq_prompt]
        old_log_probs: Log-probs from the old policy [batch, seq_response]
        old_values:   Old value estimates [batch, seq_response]
        responses:    Generated response tokens [batch, seq_response]
        rewards:      Scalar reward per sequence [batch]
        clip_epsilon: ε for PPO clipping
        gamma:        Discount factor
        lam:          λ for GAE
        kl_coef:      β — KL penalty coefficient
        value_clip:   Clipping range for value function loss

    Returns:
        total_loss (Tensor), metrics (dict)
    """
    full_seq = torch.cat([prompts, responses], dim=1)

    # 1. Forward pass: current log-probs and values
    logits = policy_model(full_seq).logits
    resp_logits = logits[:, prompts.shape[1] - 1:-1, :]
    new_log_probs = F.log_softmax(resp_logits, dim=-1)
    new_log_probs = torch.gather(
        new_log_probs, 2, responses.unsqueeze(-1)
    ).squeeze(-1)

    new_values = value_model(full_seq).squeeze(-1)[:, prompts.shape[1]:]

    # 2. Token-level KL penalty: KL(π_θ || π_ref)
    with torch.no_grad():
        ref_logits = ref_model(full_seq).logits
        ref_resp_logits = ref_logits[:, prompts.shape[1] - 1:-1, :]
        ref_log_probs = F.log_softmax(ref_resp_logits, dim=-1)
        ref_log_probs = torch.gather(
            ref_log_probs, 2, responses.unsqueeze(-1)
        ).squeeze(-1)

    kl_per_token = new_log_probs - ref_log_probs

    # 3. Adjusted reward: r(x,y) − β * KL
    adjusted_rewards = -kl_coef * kl_per_token
    adjusted_rewards[:, -1] += rewards

    # 4. GAE advantage estimation
    with torch.no_grad():
        advantages = torch.zeros_like(adjusted_rewards)
        last_gae = 0
        for t in reversed(range(adjusted_rewards.shape[1])):
            next_value = 0 if t == adjusted_rewards.shape[1] - 1 else old_values[:, t + 1]
            delta = adjusted_rewards[:, t] + gamma * next_value - old_values[:, t]
            advantages[:, t] = last_gae = delta + gamma * lam * last_gae
        returns = advantages + old_values

    # 5. PPO clipped policy objective
    ratio = torch.exp(new_log_probs - old_log_probs)
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1 - clip_epsilon, 1 + clip_epsilon) * advantages
    policy_loss = -torch.min(surr1, surr2).mean()

    # 6. Clipped value function loss
    value_pred_clipped = old_values + torch.clamp(
        new_values - old_values, -value_clip, value_clip
    )
    vf_loss1 = (new_values - returns) ** 2
    vf_loss2 = (value_pred_clipped - returns) ** 2
    value_loss = 0.5 * torch.max(vf_loss1, vf_loss2).mean()

    # 7. Entropy bonus
    entropy = -(torch.exp(new_log_probs) * new_log_probs).mean()

    total_loss = policy_loss + 0.5 * value_loss - 0.01 * entropy

    return total_loss, {
        "policy_loss": policy_loss.item(),
        "value_loss": value_loss.item(),
        "entropy": entropy.item(),
        "kl_mean": kl_per_token.mean().item(),
        "ratio_mean": ratio.mean().item(),
    }


if __name__ == "__main__":
    print("PPO step utilities loaded.")
    print("Key hyperparameters:")
    print("  clip_epsilon = 0.2  — max update size per step")
    print("  kl_coef      = 0.1  — KL penalty strength")
    print("  lam          = 0.95 — GAE bias/variance trade-off")
    print("  gamma        = 1.0  — discount (no discounting for LLMs)")
