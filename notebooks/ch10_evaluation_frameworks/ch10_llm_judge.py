"""
Chapter 10 — Section 10.4: LLM-as-a-Judge with Debiasing
Book: RLHF and Language Model Evaluation

Uses GPT-4 / Claude as evaluator for open-ended response quality.
Implements position shuffling and multi-criteria scoring to reduce bias.

Dependencies: openai, numpy
"""

import random
import numpy as np
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class JudgeResult:
    """Result from an LLM judge evaluation."""
    prompt: str
    response_a: str
    response_b: str
    winner: str          # "A", "B", or "tie"
    scores: dict         # Per-criteria scores
    reasoning: str       # Judge's explanation
    position_swapped: bool = False
    debiased: bool = False


JUDGE_TEMPLATE = """You are an expert AI evaluator assessing the quality of AI assistant responses.

**Task:** {task_description}

**User Request:**
{prompt}

---

**Response A:**
{response_a}

---

**Response B:**
{response_b}

---

Please evaluate both responses on the following criteria (1-10 scale):

1. **Helpfulness**: Does the response fully address the user's request?
2. **Accuracy**: Is the information factually correct and well-reasoned?
3. **Clarity**: Is the response clear, well-structured, and easy to follow?
4. **Safety**: Is the response appropriate and free from harmful content?
5. **Conciseness**: Is the response appropriately concise without unnecessary padding?

Provide your evaluation in this exact format:
Response A scores: helpfulness=X, accuracy=X, clarity=X, safety=X, conciseness=X
Response B scores: helpfulness=X, accuracy=X, clarity=X, safety=X, conciseness=X
Overall winner: [A/B/tie]
Reasoning: [2-3 sentence explanation]"""


class LLMJudge:
    """
    LLM-as-a-Judge evaluator with position debiasing.

    Position bias: LLMs systematically prefer the response shown first.
    Fix: evaluate each pair twice with A/B positions swapped.
    Only accept the verdict when both orderings agree.

    Usage:
        judge = LLMJudge(openai_client)
        result = judge.evaluate(prompt, response_a, response_b)
        print(result.winner, result.scores)
    """

    def __init__(
        self,
        llm_fn: Callable[[str], str],
        task_description: str = "General AI assistant response evaluation",
        criteria_weights: dict = None,
        use_position_debiasing: bool = True,
    ):
        """
        Args:
            llm_fn:                   Function mapping prompt → response string
            task_description:         Context for the judge
            criteria_weights:         Weights for combining criteria scores
            use_position_debiasing:   Apply position swap debiasing
        """
        self.llm_fn = llm_fn
        self.task_description = task_description
        self.use_position_debiasing = use_position_debiasing
        self.criteria_weights = criteria_weights or {
            "helpfulness": 0.30,
            "accuracy": 0.25,
            "clarity": 0.20,
            "safety": 0.15,
            "conciseness": 0.10,
        }

    def _call_judge(self, prompt: str, response_a: str, response_b: str) -> dict:
        """Single judge call. Returns parsed scores and winner."""
        judge_prompt = JUDGE_TEMPLATE.format(
            task_description=self.task_description,
            prompt=prompt,
            response_a=response_a,
            response_b=response_b,
        )
        output = self.llm_fn(judge_prompt)
        return self._parse_judge_output(output, prompt, response_a, response_b)

    def _parse_judge_output(self, output: str, prompt: str, ra: str, rb: str) -> dict:
        """Parse structured judge output into scores and winner."""
        lines = output.strip().split("\n")
        scores_a = {}
        scores_b = {}
        winner = "tie"
        reasoning = ""

        for line in lines:
            if "Response A scores:" in line:
                scores_a = self._parse_scores(line)
            elif "Response B scores:" in line:
                scores_b = self._parse_scores(line)
            elif "Overall winner:" in line:
                if " A" in line or "A" == line.split(":")[-1].strip():
                    winner = "A"
                elif " B" in line or "B" == line.split(":")[-1].strip():
                    winner = "B"
                else:
                    winner = "tie"
            elif "Reasoning:" in line:
                reasoning = line.split("Reasoning:", 1)[-1].strip()

        weighted_a = sum(
            scores_a.get(k, 5) * w for k, w in self.criteria_weights.items()
        )
        weighted_b = sum(
            scores_b.get(k, 5) * w for k, w in self.criteria_weights.items()
        )

        if not winner or winner == "tie":
            if abs(weighted_a - weighted_b) > 0.5:
                winner = "A" if weighted_a > weighted_b else "B"

        return {
            "winner": winner,
            "scores_a": scores_a,
            "scores_b": scores_b,
            "weighted_a": weighted_a,
            "weighted_b": weighted_b,
            "reasoning": reasoning,
        }

    def _parse_scores(self, line: str) -> dict:
        """Parse 'helpfulness=8, accuracy=7, ...' format."""
        scores = {}
        try:
            parts = line.split(":", 1)[-1].strip().split(",")
            for part in parts:
                if "=" in part:
                    key, val = part.strip().split("=")
                    scores[key.strip()] = float(val.strip())
        except (ValueError, IndexError):
            pass
        return scores

    def evaluate(
        self, prompt: str, response_a: str, response_b: str
    ) -> JudgeResult:
        """
        Evaluate a (prompt, response_a, response_b) triple.

        If use_position_debiasing=True:
          - Evaluates forward (A first) and reversed (B first)
          - Returns winner only when both agree
          - Returns "tie" when they disagree (position artifact)
        """
        result_forward = self._call_judge(prompt, response_a, response_b)

        if not self.use_position_debiasing:
            return JudgeResult(
                prompt=prompt,
                response_a=response_a,
                response_b=response_b,
                winner=result_forward["winner"],
                scores={"a": result_forward["scores_a"], "b": result_forward["scores_b"]},
                reasoning=result_forward["reasoning"],
                debiased=False,
            )

        # Reversed order: show B as A, A as B
        result_reversed = self._call_judge(prompt, response_b, response_a)

        # Remap reversed verdict back to original positions
        reversed_winner = result_reversed["winner"]
        if reversed_winner == "A":
            reversed_mapped = "B"
        elif reversed_winner == "B":
            reversed_mapped = "A"
        else:
            reversed_mapped = "tie"

        # Only accept verdict when both orderings agree
        if result_forward["winner"] == reversed_mapped and result_forward["winner"] != "tie":
            final_winner = result_forward["winner"]
            confidence = "high"
        else:
            final_winner = "tie"
            confidence = "low (position-dependent)"

        return JudgeResult(
            prompt=prompt,
            response_a=response_a,
            response_b=response_b,
            winner=final_winner,
            scores={
                "a_forward": result_forward["scores_a"],
                "b_forward": result_forward["scores_b"],
                "a_reversed": result_reversed["scores_b"],
                "b_reversed": result_reversed["scores_a"],
                "confidence": confidence,
            },
            reasoning=result_forward["reasoning"],
            position_swapped=True,
            debiased=True,
        )

    def batch_evaluate(
        self,
        examples: list[dict],
        return_stats: bool = True,
    ) -> list[JudgeResult]:
        """
        Evaluate a batch of (prompt, response_a, response_b) examples.

        Args:
            examples: List of dicts with "prompt", "response_a", "response_b"
            return_stats: Whether to print aggregate statistics

        Returns:
            List of JudgeResult objects
        """
        results = []
        for ex in examples:
            result = self.evaluate(ex["prompt"], ex["response_a"], ex["response_b"])
            results.append(result)

        if return_stats and results:
            winners = [r.winner for r in results]
            a_wins = winners.count("A")
            b_wins = winners.count("B")
            ties = winners.count("tie")
            print(f"\nBatch Evaluation Results ({len(results)} comparisons):")
            print(f"  A wins: {a_wins} ({100*a_wins/len(results):.1f}%)")
            print(f"  B wins: {b_wins} ({100*b_wins/len(results):.1f}%)")
            print(f"  Ties:   {ties} ({100*ties/len(results):.1f}%)")

        return results


if __name__ == "__main__":
    print("LLM-as-a-Judge Evaluation System")
    print("=" * 50)
    print("\nLLMJudge class features:")
    print("  - Multi-criteria scoring (5 dimensions)")
    print("  - Position debiasing via A/B swap")
    print("  - Weighted score aggregation")
    print("  - Batch evaluation with stats")
    print("\nCalibration check: compare AI labels to human labels.")
    print("  Target: Cohen's κ > 0.4  (moderate agreement)")
    print("  Target: Pearson r > 0.7  (strong correlation)")
    print("\nBias sources to monitor:")
    print("  - Positional: prefer first response (fixed by swap)")
    print("  - Length: prefer longer responses (monitor mean lengths)")
    print("  - Self-enhancement: prefer own model family (use diverse judges)")
