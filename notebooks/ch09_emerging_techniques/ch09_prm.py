"""
Chapter 9 — Section 9.1: Process Reward Models (PRMs)
Book: RLHF and Language Model Evaluation

PRMs assign rewards to intermediate reasoning steps, not just final answers.
This enables better alignment for multi-step tasks (math, coding, logic).

Monte Carlo estimation of step-level correctness:
  P(correct | step_k) ≈ fraction of rollouts from step_k that reach correct answer

Dependencies: torch, transformers, numpy
"""

import torch
import numpy as np
from dataclasses import dataclass
from typing import Callable


@dataclass
class ReasoningStep:
    """A single step in a chain-of-thought reasoning sequence."""
    text: str
    step_index: int
    mc_reward: float = 0.0         # Monte Carlo estimated correctness
    prm_score: float = 0.0         # Learned PRM score
    is_correct: bool | None = None  # Ground truth (if available)


def is_answer_correct(answer: str, ground_truth: str) -> bool:
    """
    Check if a reasoning chain reaches the correct final answer.
    Customize for your domain (math, code, QA).
    """
    answer_clean = answer.strip().lower()
    truth_clean = ground_truth.strip().lower()
    return truth_clean in answer_clean or answer_clean == truth_clean


def estimate_step_reward_monte_carlo(
    policy_model: Callable[[str], str],
    prompt: str,
    steps_so_far: list[str],
    ground_truth: str,
    num_rollouts: int = 16,
) -> float:
    """
    Monte Carlo estimation of step-level reward.

    Algorithm (Li et al., 2023 / Lightman et al., 2023):
        1. Fix the reasoning prefix (all steps so far)
        2. Sample N completions from current step to end
        3. Check which completions reach the correct answer
        4. P(correct | prefix) = correct / N

    This is an unbiased but high-variance estimator.
    High num_rollouts reduces variance at the cost of compute.

    Args:
        policy_model: Function mapping prompt → completion string
        prompt:       Original question
        steps_so_far: List of reasoning steps completed so far
        ground_truth: Correct final answer
        num_rollouts: Number of Monte Carlo samples (N)

    Returns:
        Estimated P(correct | prefix) ∈ [0, 1]
    """
    prefix = prompt + "\n" + "\n".join(steps_so_far)
    correct = 0

    for _ in range(num_rollouts):
        completion = policy_model(prefix)
        if is_answer_correct(completion, ground_truth):
            correct += 1

    return correct / num_rollouts


def annotate_chain_of_thought(
    policy_model: Callable[[str], str],
    prompt: str,
    steps: list[str],
    ground_truth: str,
    num_rollouts: int = 16,
) -> list[ReasoningStep]:
    """
    Annotate each step in a chain-of-thought with MC reward estimates.

    Returns list of ReasoningStep objects with mc_reward field populated.
    These are used as training signal for the PRM.

    PRM Training Data Format:
        Input:  (prompt + step_1 + ... + step_k)
        Target: mc_reward(step_k)   [regression or classification]
    """
    annotated_steps = []
    for i, step in enumerate(steps):
        steps_so_far = steps[:i + 1]
        mc_reward = estimate_step_reward_monte_carlo(
            policy_model, prompt, steps_so_far, ground_truth, num_rollouts
        )
        annotated_steps.append(ReasoningStep(
            text=step,
            step_index=i,
            mc_reward=mc_reward,
        ))

    return annotated_steps


def beam_search_with_prm(
    policy_model: Callable[[str], str],
    prm_model: Callable[[str], float],
    prompt: str,
    beam_width: int = 4,
    max_steps: int = 8,
    step_separator: str = "\n",
) -> str:
    """
    Process Reward Model-guided beam search for reasoning.

    Instead of sampling greedily, maintains beam_width candidate chains.
    At each step, scores all candidates with PRM and prunes to top-k.

    PRM-Guided Beam Search algorithm:
        1. Initialize beam = [prompt]
        2. For each step t:
           a. Expand each beam candidate: sample next_step from policy
           b. Score each candidate with PRM: s = prm(candidate + next_step)
           c. Keep top-k candidates by PRM score
        3. Return best candidate at max_steps

    Args:
        policy_model: Function mapping context → next reasoning step
        prm_model:    Function mapping reasoning chain → quality score
        prompt:       Question/task to solve
        beam_width:   Number of candidates to maintain (B)
        max_steps:    Maximum reasoning steps

    Returns:
        Best reasoning chain found
    """
    beams = [(prompt, 0.0)]  # (context, cumulative_score)

    for step in range(max_steps):
        new_beams = []
        for context, _ in beams:
            next_step = policy_model(context)
            new_context = context + step_separator + next_step
            prm_score = prm_model(new_context)
            new_beams.append((new_context, prm_score))

        # Sort by PRM score and keep top-k
        new_beams.sort(key=lambda x: x[1], reverse=True)
        beams = new_beams[:beam_width]

    best_chain = beams[0][0]
    return best_chain


if __name__ == "__main__":
    print("Process Reward Models (PRMs)")
    print("=" * 50)
    print("\nORM (Outcome Reward Model) vs PRM (Process Reward Model):")
    print("  ORM: reward only for correct final answer")
    print("       → cannot distinguish correct answer via wrong steps")
    print("  PRM: reward for each correct intermediate step")
    print("       → better credit assignment, enables step-level guidance")
    print("\nMonte Carlo estimation:")
    print("  P(correct | step_k) = average over N rollouts from step_k")
    print("  Variance ∝ 1/N → use N=16-64 for stable estimates")
    print("\nApplications:")
    print("  1. Training signal for PRM (via MC annotations)")
    print("  2. Beam search decoding (PRM scores each step)")
    print("  3. Best-of-N selection (select best chain by PRM)")
