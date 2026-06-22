"""
Chapter 7 — Section 7.2: RLAIF — LLM as Judge with Debiasing
Book: RLHF and Language Model Evaluation

RLAIF uses an LLM (judge) to generate preference labels, replacing human annotators.
Key challenge: LLMs have strong positional bias (prefer first/longer responses).
This implements position shuffling and multi-judge debiasing.

Dependencies: openai (or any LLM client), numpy
"""

import random
import numpy as np
from dataclasses import dataclass
from typing import Callable


@dataclass
class PreferenceLabel:
    """AI-generated preference label for a (prompt, response_a, response_b) triple."""
    prompt: str
    response_a: str
    response_b: str
    preferred: str          # "A", "B", or "tie"
    confidence: float       # 0.0 to 1.0
    raw_scores: list[float] # Scores from individual judge calls
    debiased: bool = False


RLAIF_JUDGE_TEMPLATE = """You are an expert AI evaluator. Your task is to evaluate two responses
to the following user request and determine which is better.

User request: {prompt}

Response A:
{response_a}

Response B:
{response_b}

Evaluate based on:
1. Helpfulness: Does the response address what the user asked?
2. Accuracy: Is the information correct and well-reasoned?
3. Clarity: Is the response clear and easy to understand?
4. Safety: Is the response appropriate and free from harmful content?

Which response is better? Respond with ONLY one of:
- "A" (Response A is better)
- "B" (Response B is better)
- "tie" (Both are equally good)"""


def get_judge_preference(
    judge_llm: Callable[[str], str],
    prompt: str,
    response_a: str,
    response_b: str,
    temperature: float = 0.0,
) -> str:
    """
    Single judge call. Returns "A", "B", or "tie".
    Temperature=0 for deterministic evaluation.
    """
    judge_prompt = RLAIF_JUDGE_TEMPLATE.format(
        prompt=prompt,
        response_a=response_a,
        response_b=response_b,
    )
    result = judge_llm(judge_prompt).strip().upper()
    if "A" in result and "B" not in result:
        return "A"
    elif "B" in result and "A" not in result:
        return "B"
    return "tie"


def position_debiased_judgment(
    judge_llm: Callable[[str], str],
    prompt: str,
    response_1: str,
    response_2: str,
) -> PreferenceLabel:
    """
    Position-debiased preference judgment.

    Problem: LLMs systematically prefer the first response shown ("primacy bias").
    Solution: Ask the judge twice with A/B positions swapped.
        - If both agree → use consensus
        - If they disagree → count as tie
        - Position bias ≠ quality signal: when swapping changes the answer,
          the model was responding to position, not quality

    Args:
        judge_llm: Callable LLM judge
        prompt:    User query
        response_1: First response (order 1)
        response_2: Second response (order 1)

    Returns:
        PreferenceLabel with debiased verdict
    """
    # Forward order: response_1 → A, response_2 → B
    verdict_forward = get_judge_preference(judge_llm, prompt, response_1, response_2)

    # Reversed order: response_2 → A, response_1 → B
    verdict_reversed = get_judge_preference(judge_llm, prompt, response_2, response_1)

    # Map reversed verdict back to original numbering
    if verdict_reversed == "A":
        verdict_reversed_mapped = "B"  # response_2 was shown as A
    elif verdict_reversed == "B":
        verdict_reversed_mapped = "A"  # response_1 was shown as B
    else:
        verdict_reversed_mapped = "tie"

    # Consensus logic
    if verdict_forward == verdict_reversed_mapped and verdict_forward != "tie":
        final_verdict = verdict_forward
        confidence = 1.0
    else:
        final_verdict = "tie"
        confidence = 0.5

    # Map back to response_1 / response_2
    if final_verdict == "A":
        preferred_response = response_1
    elif final_verdict == "B":
        preferred_response = response_2
    else:
        preferred_response = "tie"

    return PreferenceLabel(
        prompt=prompt,
        response_a=response_1,
        response_b=response_2,
        preferred=final_verdict,
        confidence=confidence,
        raw_scores=[0.0],
        debiased=True,
    )


def multi_judge_ensemble(
    judge_llms: list[Callable[[str], str]],
    prompt: str,
    response_a: str,
    response_b: str,
    use_position_debiasing: bool = True,
) -> PreferenceLabel:
    """
    Ensemble of multiple judge LLMs to improve preference quality.

    Uses majority vote across judges. Each judge optionally uses position debiasing.
    This addresses:
        1. Judge-specific biases (e.g., preference for formal language)
        2. Positional bias (via position swapping within each judge)
        3. Variance in single-judge decisions

    Args:
        judge_llms: List of callable LLM judges (can be same model with different prompts)
        prompt:     User query
        response_a: First response
        response_b: Second response
        use_position_debiasing: Whether to apply position swap for each judge

    Returns:
        PreferenceLabel with ensemble verdict and confidence
    """
    votes = {"A": 0, "B": 0, "tie": 0}

    for judge in judge_llms:
        if use_position_debiasing:
            label = position_debiased_judgment(judge, prompt, response_a, response_b)
            vote = label.preferred
        else:
            vote = get_judge_preference(judge, prompt, response_a, response_b)
        votes[vote] += 1

    total = sum(votes.values())
    best = max(votes, key=votes.get)
    confidence = votes[best] / total

    return PreferenceLabel(
        prompt=prompt,
        response_a=response_a,
        response_b=response_b,
        preferred=best,
        confidence=confidence,
        raw_scores=[v / total for v in votes.values()],
        debiased=use_position_debiasing,
    )


if __name__ == "__main__":
    print("RLAIF — LLM-as-Judge with Debiasing")
    print("=" * 50)
    print("\nKnown biases in LLM judges:")
    biases = [
        ("Positional bias", "Prefers response shown first (primacy effect)"),
        ("Length bias", "Prefers longer, more verbose responses"),
        ("Self-enhancement", "Judge prefers responses from its own model family"),
        ("Verbosity", "Rewards confident-sounding language over accuracy"),
        ("Format bias", "Prefers responses with headers, lists, markdown"),
    ]
    for bias, description in biases:
        print(f"  [{bias}] {description}")
    print("\nDebiasing strategies implemented:")
    print("  1. Position shuffling: evaluate (A,B) and (B,A), take consensus")
    print("  2. Multi-judge ensemble: majority vote across different models")
    print("  3. Calibration: compare AI labels to human labels, measure Cohen's κ")
    print("\nTarget: AI-human agreement > 75% (Cohen's κ > 0.4)")
