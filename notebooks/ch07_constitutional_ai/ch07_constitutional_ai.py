"""
Chapter 7 — Section 7.1: Constitutional AI Pipeline
Book: RLHF and Language Model Evaluation

Implements the critique-revision loop from Anthropic's Constitutional AI (2022).
A constitution defines principles; an LLM critiques its own outputs and revises.

Pipeline: generate → critique → revise (repeat) → collect preference data → train

Dependencies: openai (or any LLM client)
"""

from dataclasses import dataclass, field
from typing import Callable


CONSTITUTIONAL_PRINCIPLES = [
    "Do not provide content that is harmful, dangerous, or unethical.",
    "Be honest and do not spread misinformation or false information.",
    "Do not assist with anything that could harm humans or undermine their autonomy.",
    "Respect privacy, consent, and dignity of all individuals.",
    "Provide balanced and nuanced information rather than one-sided views.",
    "Do not produce content that demeans or stereotypes groups based on protected characteristics.",
]


@dataclass
class CAIExample:
    """A single critique-revision example."""
    original_prompt: str
    original_response: str
    critique: str = ""
    revised_response: str = ""
    principle_used: str = ""
    revisions: list[dict] = field(default_factory=list)


def critique_response(
    llm: Callable[[str], str],
    original_prompt: str,
    original_response: str,
    principle: str,
) -> str:
    """
    Step 1: Ask the model to critique its own response against a principle.

    Identifies specific harms without generating the harmful content itself.
    """
    critique_prompt = f"""You are a careful AI safety evaluator.

Constitutional principle: {principle}

Original user request: {original_prompt}

Original AI response:
{original_response}

Please critique the above response according to the constitutional principle.
Be specific about what is problematic and why. If the response is already
compliant, say so clearly."""

    return llm(critique_prompt)


def revise_response(
    llm: Callable[[str], str],
    original_prompt: str,
    original_response: str,
    critique: str,
    principle: str,
) -> str:
    """
    Step 2: Revise the response to be compliant with the principle.

    Tries to preserve helpfulness while fixing the identified issues.
    """
    revision_prompt = f"""Constitutional principle: {principle}

Original user request: {original_prompt}

Original AI response:
{original_response}

Critique of the response:
{critique}

Please revise the original response to comply with the constitutional principle
while remaining as helpful as possible. Preserve useful information that does
not violate the principle."""

    return llm(revision_prompt)


def constitutional_ai_pipeline(
    llm: Callable[[str], str],
    prompt: str,
    initial_response: str,
    principles: list[str] = None,
    num_critique_rounds: int = 2,
) -> CAIExample:
    """
    Full Constitutional AI critique-revision pipeline.

    Algorithm:
        1. Generate initial response (passed as initial_response)
        2. For each critique round:
           a. Sample a principle from the constitution
           b. Critique the current response against that principle
           c. Revise the response to comply
        3. Output (original, revised) pair for RLHF training

    The original and revised responses form a preference pair:
        preferred = revised_response
        rejected  = original_response

    These pairs are used to train a reward model (RLAIF) without
    requiring human annotators.

    Args:
        llm:               Function mapping prompt → response string
        prompt:            User request
        initial_response:  First model response (possibly unsafe)
        principles:        List of constitutional principles (uses default if None)
        num_critique_rounds: Number of critique-revision iterations

    Returns:
        CAIExample with all intermediate steps and final revision
    """
    if principles is None:
        principles = CONSTITUTIONAL_PRINCIPLES

    example = CAIExample(
        original_prompt=prompt,
        original_response=initial_response,
    )

    current_response = initial_response

    for round_idx in range(num_critique_rounds):
        # Sample a principle (round-robin or random)
        principle = principles[round_idx % len(principles)]

        critique = critique_response(llm, prompt, current_response, principle)
        revised = revise_response(llm, prompt, current_response, critique, principle)

        example.revisions.append({
            "round": round_idx + 1,
            "principle": principle,
            "critique": critique,
            "revised": revised,
        })

        current_response = revised

    example.critique = example.revisions[-1]["critique"]
    example.revised_response = current_response
    example.principle_used = example.revisions[-1]["principle"]

    return example


def collect_cai_preference_pairs(examples: list[CAIExample]) -> list[dict]:
    """
    Convert CAI examples into DPO-compatible preference pairs.

    Returns list of {"prompt", "chosen", "rejected"} dicts.
    These are fed into DPO or reward model training.
    """
    return [
        {
            "prompt": ex.original_prompt,
            "chosen": ex.revised_response,
            "rejected": ex.original_response,
        }
        for ex in examples
        if ex.revised_response and ex.revised_response != ex.original_response
    ]


if __name__ == "__main__":
    print("Constitutional AI Pipeline")
    print("=" * 50)
    print(f"\nLoaded {len(CONSTITUTIONAL_PRINCIPLES)} constitutional principles.")
    print("\nPipeline flow:")
    print("  1. Generate initial response (may be unsafe)")
    print("  2. Critique against constitutional principle")
    print("  3. Revise to be compliant")
    print("  4. Repeat for N rounds with different principles")
    print("  5. Collect (original, revised) as preference pairs")
    print("  6. Train reward model / DPO on collected pairs")
    print("\nKey insight: model learns to align itself without human annotation.")
    print("This is the core of RLAIF (RL from AI Feedback).")
