"""
Chapter 15 — Section 15.2: Drift Detection for LLM Services
Book: RLHF and Language Model Evaluation

Detects distribution shift in:
  1. Input distribution (embedding drift via KS test)
  2. Output quality distribution (Mann-Whitney U test)

Drift signals model degradation, data distribution changes,
or the need for retraining.

Dependencies: numpy, scipy, sklearn (optional: sentence-transformers)
"""

import numpy as np
from scipy import stats
from dataclasses import dataclass, field
from collections import deque
from typing import Callable


@dataclass
class DriftReport:
    """Results of a drift detection test."""
    test_type: str
    statistic: float
    p_value: float
    drift_detected: bool
    baseline_n: int
    current_n: int
    alpha: float = 0.05
    effect_size: float = 0.0
    recommendation: str = ""


class EmbeddingDriftDetector:
    """
    Detects input distribution drift using sentence embeddings + KS test.

    Algorithm:
        1. Maintain baseline embedding distribution from a reference window
        2. Compare each dimension of new embeddings to baseline using KS test
        3. Apply Bonferroni correction for multiple testing
        4. Flag drift if any dimension shows significant shift

    Uses PCA to reduce dimensions before KS test (avoids curse of dimensionality).

    Usage:
        detector = EmbeddingDriftDetector(embedding_model)
        detector.update_baseline(reference_texts)
        report = detector.detect_drift(current_texts)
    """

    def __init__(
        self,
        embedding_fn: Callable[[list[str]], np.ndarray],
        window_size: int = 1000,
        n_components: int = 50,
        alpha: float = 0.05,
    ):
        """
        Args:
            embedding_fn:  Function(list[str]) → np.ndarray [n, d_embed]
            window_size:   Number of samples to maintain in buffer
            n_components:  PCA components for dimensionality reduction
            alpha:         Significance level for KS test
        """
        self.embedding_fn = embedding_fn
        self.window_size = window_size
        self.n_components = n_components
        self.alpha = alpha

        self.baseline_embeddings: np.ndarray = None
        self.current_window: deque = deque(maxlen=window_size)
        self._pca = None

    def update_baseline(self, reference_texts: list[str]):
        """Set baseline distribution from reference texts."""
        raw_embeddings = self.embedding_fn(reference_texts)
        self.baseline_embeddings = self._reduce_dimensions(raw_embeddings, fit=True)
        print(f"Baseline set: {len(reference_texts)} samples, {self.baseline_embeddings.shape[1]}D")

    def _reduce_dimensions(self, embeddings: np.ndarray, fit: bool = False) -> np.ndarray:
        """Apply PCA dimensionality reduction."""
        if embeddings.shape[1] <= self.n_components:
            return embeddings

        try:
            from sklearn.decomposition import PCA
            if fit or self._pca is None:
                self._pca = PCA(n_components=self.n_components)
                return self._pca.fit_transform(embeddings)
            return self._pca.transform(embeddings)
        except ImportError:
            return embeddings[:, :self.n_components]

    def add_samples(self, texts: list[str]):
        """Add new samples to the current window."""
        embeddings = self.embedding_fn(texts)
        reduced = self._reduce_dimensions(embeddings)
        for emb in reduced:
            self.current_window.append(emb)

    def detect_drift(self, current_texts: list[str] = None) -> DriftReport:
        """
        Run KS test to detect embedding drift.

        Kolmogorov-Smirnov test for each PCA dimension.
        p < alpha/n_dims after Bonferroni correction → drift detected.

        Args:
            current_texts: If provided, add to buffer before testing

        Returns:
            DriftReport with test statistics and drift flag
        """
        if self.baseline_embeddings is None:
            raise RuntimeError("Call update_baseline() before detect_drift()")

        if current_texts:
            self.add_samples(current_texts)

        if len(self.current_window) < 50:
            return DriftReport(
                test_type="ks_test_embedding",
                statistic=0.0,
                p_value=1.0,
                drift_detected=False,
                baseline_n=len(self.baseline_embeddings),
                current_n=len(self.current_window),
                recommendation="Insufficient samples for drift detection (need >= 50)",
            )

        current_embeddings = np.array(list(self.current_window))
        n_dims = self.baseline_embeddings.shape[1]
        corrected_alpha = self.alpha / n_dims  # Bonferroni correction

        ks_statistics = []
        p_values = []
        for dim in range(n_dims):
            stat, p = stats.ks_2samp(
                self.baseline_embeddings[:, dim],
                current_embeddings[:, dim],
            )
            ks_statistics.append(stat)
            p_values.append(p)

        max_stat = float(np.max(ks_statistics))
        min_p = float(np.min(p_values))
        drift_detected = min_p < corrected_alpha

        if drift_detected:
            drifted_dims = [i for i, p in enumerate(p_values) if p < corrected_alpha]
            recommendation = f"Drift detected in {len(drifted_dims)}/{n_dims} dimensions. Consider retraining."
        else:
            recommendation = "No significant input drift detected."

        return DriftReport(
            test_type="ks_test_embedding",
            statistic=max_stat,
            p_value=min_p,
            drift_detected=drift_detected,
            baseline_n=len(self.baseline_embeddings),
            current_n=len(self.current_window),
            alpha=corrected_alpha,
            recommendation=recommendation,
        )


class QualityDriftMonitor:
    """
    Monitors output quality distribution for drift using Mann-Whitney U test.

    Compares a rolling window of quality scores to the baseline.
    Detects degradation in model outputs over time.

    Usage:
        monitor = QualityDriftMonitor(baseline_scores)
        monitor.add_scores(new_scores)
        report = monitor.check_drift()
    """

    def __init__(
        self,
        baseline_scores: list[float],
        window_size: int = 200,
        alpha: float = 0.05,
        min_effect_size: float = 0.2,
    ):
        """
        Args:
            baseline_scores:  Reference quality scores (from initial deployment)
            window_size:      Rolling window for current scores
            alpha:            Significance level
            min_effect_size:  Minimum practical effect to care about (Cohen's d)
        """
        self.baseline = np.array(baseline_scores)
        self.window_size = window_size
        self.alpha = alpha
        self.min_effect_size = min_effect_size
        self.current_window: deque = deque(maxlen=window_size)

    def add_scores(self, scores: list[float]):
        """Add new quality scores to the monitoring window."""
        for s in scores:
            self.current_window.append(s)

    def check_drift(self) -> DriftReport:
        """
        Mann-Whitney U test for quality score distribution shift.

        Nonparametric test — no normality assumption.
        Detects if current scores tend to be higher or lower than baseline.

        Returns:
            DriftReport (drift_detected=True → investigate or retrain)
        """
        if len(self.current_window) < 30:
            return DriftReport(
                test_type="mann_whitney_u",
                statistic=0.0,
                p_value=1.0,
                drift_detected=False,
                baseline_n=len(self.baseline),
                current_n=len(self.current_window),
                recommendation="Insufficient samples (need >= 30)",
            )

        current = np.array(list(self.current_window))
        stat, p_value = stats.mannwhitneyu(
            self.baseline, current, alternative="two-sided"
        )

        pooled_std = np.sqrt((self.baseline.std()**2 + current.std()**2) / 2)
        effect_size = abs(self.baseline.mean() - current.mean()) / (pooled_std + 1e-9)

        drift_detected = p_value < self.alpha and effect_size > self.min_effect_size

        direction = "degradation" if current.mean() < self.baseline.mean() else "improvement"
        if drift_detected:
            recommendation = (
                f"Quality {direction} detected: "
                f"baseline={self.baseline.mean():.3f}, current={current.mean():.3f}. "
                f"Effect size={effect_size:.3f}. "
                f"{'Retrain recommended.' if direction == 'degradation' else 'Document improvement.'}"
            )
        else:
            recommendation = f"Quality stable. Current mean: {current.mean():.3f} (baseline: {self.baseline.mean():.3f})"

        return DriftReport(
            test_type="mann_whitney_u",
            statistic=float(stat),
            p_value=float(p_value),
            drift_detected=drift_detected,
            baseline_n=len(self.baseline),
            current_n=len(self.current_window),
            alpha=self.alpha,
            effect_size=float(effect_size),
            recommendation=recommendation,
        )


if __name__ == "__main__":
    print("Drift Detection for LLM Services")
    print("=" * 50)
    print("\nTwo types of drift to monitor:")
    print("  1. Input drift:   KS test on sentence embeddings (data distribution)")
    print("  2. Quality drift: Mann-Whitney U test on quality scores (model degradation)")
    print("\nSimulation — Quality Drift:")
    baseline = np.random.normal(0.8, 0.1, 200).tolist()
    monitor = QualityDriftMonitor(baseline, window_size=100)
    monitor.add_scores(np.random.normal(0.8, 0.1, 100).tolist())
    report = monitor.check_drift()
    print(f"  No drift scenario:   p={report.p_value:.3f}, drift={report.drift_detected}")
    monitor2 = QualityDriftMonitor(baseline, window_size=100)
    monitor2.add_scores(np.random.normal(0.6, 0.1, 100).tolist())
    report2 = monitor2.check_drift()
    print(f"  Degradation scenario: p={report2.p_value:.4f}, drift={report2.drift_detected}")
    print(f"  {report2.recommendation}")
