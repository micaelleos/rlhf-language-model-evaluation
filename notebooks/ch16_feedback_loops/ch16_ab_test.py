"""
Chapter 16 — Section 16.2: A/B Testing for LLM Versions
Book: RLHF and Language Model Evaluation

Statistical A/B testing framework for LLM deployment decisions.
Uses hash-based traffic routing for deterministic assignment,
Mann-Whitney U for significance testing, and effect size analysis.

Traffic split strategies:
  - Gradual rollout: 5% → 20% → 50% → 100%
  - Champion/challenger: stable 90/10 split
  - Multi-armed bandit: dynamic allocation based on performance

Dependencies: numpy, scipy
"""

import hashlib
import numpy as np
from scipy import stats
from dataclasses import dataclass, field
from typing import Callable
import time


@dataclass
class ABTestConfig:
    """Configuration for an A/B test between two model versions."""
    test_name: str
    model_a: str
    model_b: str
    traffic_split: float = 0.5          # Fraction of traffic sent to B
    min_samples_per_arm: int = 200
    alpha: float = 0.05                 # Significance level
    min_effect_size: float = 0.05       # Minimum practical difference to detect


@dataclass
class ABTestResult:
    """Statistical results of an A/B test."""
    test_name: str
    model_a: str
    model_b: str
    n_a: int
    n_b: int
    mean_a: float
    mean_b: float
    uplift: float                 # (mean_b - mean_a) / mean_a
    p_value: float
    statistically_significant: bool
    practically_significant: bool
    effect_size: float
    confidence_interval: tuple[float, float]
    recommendation: str
    winner: str | None


class ABTestRouter:
    """
    Hash-based A/B test traffic router with statistical significance testing.

    Hash-based routing guarantees:
        1. Same user always gets same model (consistency)
        2. Assignment is deterministic and reproducible
        3. No session state required

    Usage:
        router = ABTestRouter(ABTestConfig("dpo_vs_ppo", "model_a", "model_b", 0.5))
        model = router.get_model(user_id)
        response = model.generate(prompt)
        router.record_outcome(user_id, quality_score=0.8)
        result = router.analyze()
    """

    def __init__(self, config: ABTestConfig):
        self.config = config
        self.outcomes_a: list[float] = []
        self.outcomes_b: list[float] = []
        self.assignments: dict[str, str] = {}
        self.start_time = time.time()

    def get_assignment(self, user_id: str) -> str:
        """
        Assign user to model variant using consistent hashing.

        Hash-based assignment:
            1. Hash(test_name + user_id) → [0, 1)
            2. If hash < traffic_split → model B
               Else → model A

        Property: same user_id always maps to same model.
        This prevents within-session inconsistency.
        """
        if user_id in self.assignments:
            return self.assignments[user_id]

        hash_key = f"{self.config.test_name}:{user_id}"
        hash_value = int(hashlib.md5(hash_key.encode()).hexdigest(), 16)
        normalized = (hash_value % 10000) / 10000.0

        assignment = "B" if normalized < self.config.traffic_split else "A"
        self.assignments[user_id] = assignment
        return assignment

    def get_model_name(self, user_id: str) -> str:
        """Get the model name for a user."""
        assignment = self.get_assignment(user_id)
        return self.config.model_b if assignment == "B" else self.config.model_a

    def record_outcome(self, user_id: str, quality_score: float):
        """
        Record a quality outcome for a user's response.

        Args:
            user_id:       User identifier (determines model assignment)
            quality_score: Quality metric [0, 1] (from human eval or LLM judge)
        """
        assignment = self.get_assignment(user_id)
        if assignment == "A":
            self.outcomes_a.append(quality_score)
        else:
            self.outcomes_b.append(quality_score)

    def get_current_stats(self) -> dict:
        """Get current statistics without running significance test."""
        n_a = len(self.outcomes_a)
        n_b = len(self.outcomes_b)

        return {
            "n_a": n_a,
            "n_b": n_b,
            "mean_a": np.mean(self.outcomes_a) if self.outcomes_a else None,
            "mean_b": np.mean(self.outcomes_b) if self.outcomes_b else None,
            "has_enough_data": n_a >= self.config.min_samples_per_arm and n_b >= self.config.min_samples_per_arm,
            "runtime_hours": (time.time() - self.start_time) / 3600,
        }

    def analyze(self) -> ABTestResult:
        """
        Run statistical significance test between A and B.

        Mann-Whitney U test (nonparametric):
            - No normality assumption
            - Robust to outliers (quality scores have heavy tails)
            - Tests P(B > A) > 0.5

        Effect size: Cohen's d
            d < 0.2:  negligible
            d = 0.2:  small
            d = 0.5:  medium
            d = 0.8:  large

        Returns:
            ABTestResult with recommendation
        """
        n_a = len(self.outcomes_a)
        n_b = len(self.outcomes_b)

        if n_a < self.config.min_samples_per_arm or n_b < self.config.min_samples_per_arm:
            return ABTestResult(
                test_name=self.config.test_name,
                model_a=self.config.model_a,
                model_b=self.config.model_b,
                n_a=n_a,
                n_b=n_b,
                mean_a=np.mean(self.outcomes_a) if self.outcomes_a else 0.0,
                mean_b=np.mean(self.outcomes_b) if self.outcomes_b else 0.0,
                uplift=0.0,
                p_value=1.0,
                statistically_significant=False,
                practically_significant=False,
                effect_size=0.0,
                confidence_interval=(float("-inf"), float("inf")),
                recommendation=f"Insufficient data: need {self.config.min_samples_per_arm} samples per arm (have {n_a} A, {n_b} B)",
                winner=None,
            )

        arr_a = np.array(self.outcomes_a)
        arr_b = np.array(self.outcomes_b)

        mean_a = float(arr_a.mean())
        mean_b = float(arr_b.mean())
        uplift = (mean_b - mean_a) / (mean_a + 1e-9)

        stat, p_value = stats.mannwhitneyu(arr_a, arr_b, alternative="two-sided")
        p_value = float(p_value)
        statistically_significant = p_value < self.config.alpha

        pooled_std = np.sqrt((arr_a.std()**2 + arr_b.std()**2) / 2)
        effect_size = float(abs(mean_b - mean_a) / (pooled_std + 1e-9))
        practically_significant = abs(uplift) > self.config.min_effect_size

        se = np.sqrt(arr_a.var() / n_a + arr_b.var() / n_b)
        ci_lower = mean_b - mean_a - 1.96 * se
        ci_upper = mean_b - mean_a + 1.96 * se
        confidence_interval = (float(ci_lower), float(ci_upper))

        if statistically_significant and practically_significant:
            if mean_b > mean_a:
                winner = "B"
                recommendation = f"Deploy {self.config.model_b}: {uplift:+.1%} uplift (p={p_value:.3f}, effect_size={effect_size:.2f})"
            else:
                winner = "A"
                recommendation = f"Keep {self.config.model_a}: model B underperforms by {-uplift:.1%}"
        elif statistically_significant and not practically_significant:
            winner = None
            recommendation = "Statistically significant but practically negligible difference. Keep current model."
        else:
            winner = None
            recommendation = "No significant difference detected. Continue collecting data or conclude equivalence."

        return ABTestResult(
            test_name=self.config.test_name,
            model_a=self.config.model_a,
            model_b=self.config.model_b,
            n_a=n_a,
            n_b=n_b,
            mean_a=mean_a,
            mean_b=mean_b,
            uplift=uplift,
            p_value=p_value,
            statistically_significant=statistically_significant,
            practically_significant=practically_significant,
            effect_size=effect_size,
            confidence_interval=confidence_interval,
            recommendation=recommendation,
            winner=winner,
        )


def run_simulation(
    n_users: int = 1000,
    true_improvement: float = 0.05,
    noise_std: float = 0.15,
):
    """
    Simulate an A/B test to verify the framework.

    Args:
        n_users:          Number of simulated users
        true_improvement: True quality improvement of model B over A
        noise_std:        Standard deviation of quality scores
    """
    config = ABTestConfig(
        test_name="simulation",
        model_a="sft_model",
        model_b="dpo_model",
        traffic_split=0.5,
        min_samples_per_arm=100,
    )
    router = ABTestRouter(config)

    for i in range(n_users):
        user_id = f"user_{i:06d}"
        assignment = router.get_assignment(user_id)
        if assignment == "A":
            score = np.random.normal(0.75, noise_std)
        else:
            score = np.random.normal(0.75 + true_improvement, noise_std)
        score = max(0.0, min(1.0, score))
        router.record_outcome(user_id, score)

    return router.analyze()


if __name__ == "__main__":
    print("A/B Testing Framework for LLM Versions")
    print("=" * 50)
    print("\nRunning simulation (N=1000, true_improvement=5%)...")
    result = run_simulation(n_users=1000, true_improvement=0.05)
    print(f"\nA/B Test Results:")
    print(f"  Model A: {result.model_a} (n={result.n_a}, mean={result.mean_a:.4f})")
    print(f"  Model B: {result.model_b} (n={result.n_b}, mean={result.mean_b:.4f})")
    print(f"  Uplift:  {result.uplift:+.1%}")
    print(f"  p-value: {result.p_value:.4f}")
    print(f"  Effect size (Cohen's d): {result.effect_size:.3f}")
    print(f"  95% CI: [{result.confidence_interval[0]:.4f}, {result.confidence_interval[1]:.4f}]")
    print(f"  Winner: {result.winner}")
    print(f"  Recommendation: {result.recommendation}")
