"""
Chapter 16 — Section 16.1: Feedback Collection and Processing Pipeline
Book: RLHF and Language Model Evaluation

Implements explicit (ratings, corrections) and implicit (clicks, dwell time)
feedback collection for continuous model improvement.

Feedback drives the retraining loop:
    Collect → Filter → Label → Retrain

Dependencies: pydantic, numpy
"""

import time
import numpy as np
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class FeedbackType(Enum):
    EXPLICIT_RATING = "explicit_rating"
    EXPLICIT_CORRECTION = "explicit_correction"
    EXPLICIT_FLAG = "explicit_flag"
    IMPLICIT_CLICK = "implicit_click"
    IMPLICIT_COPY = "implicit_copy"
    IMPLICIT_DWELL = "implicit_dwell"
    IMPLICIT_CONTINUE = "implicit_continue"
    IMPLICIT_STOP = "implicit_stop"


@dataclass
class ExplicitFeedback:
    """
    Direct human feedback on model outputs.

    Types:
        thumbs_up / thumbs_down:   Binary preference
        rating (1-5):              Scalar quality
        correction:                Human-provided better response
        flag:                      Content violation report
    """
    request_id: str
    prompt: str
    response: str
    model: str
    feedback_type: str                   # "thumbs_up", "thumbs_down", "rating", "correction", "flag"
    rating: float | None = None          # 1-5 for rating type
    correction: str | None = None        # Better response for correction type
    flag_reason: str | None = None       # Reason for flagging
    user_id: str = "anonymous"
    timestamp: float = field(default_factory=time.time)
    metadata: dict = field(default_factory=dict)

    def to_preference_pair(self) -> dict | None:
        """
        Convert to DPO-compatible preference pair for retraining.

        Returns None if conversion is not applicable.
        """
        if self.feedback_type == "correction" and self.correction:
            return {
                "prompt": self.prompt,
                "chosen": self.correction,
                "rejected": self.response,
                "source": "explicit_correction",
            }
        elif self.feedback_type == "thumbs_up":
            return {
                "prompt": self.prompt,
                "chosen": self.response,
                "source": "thumbs_up",
            }
        elif self.feedback_type == "thumbs_down":
            return {
                "prompt": self.prompt,
                "rejected": self.response,
                "source": "thumbs_down",
            }
        return None


@dataclass
class ImplicitFeedback:
    """
    Behavioral signals inferred from user interaction patterns.

    These signals are noisier than explicit feedback but much more abundant.
    Must be carefully calibrated before use in training.

    Quality indicators:
        High quality:  long dwell time, copy to clipboard, continued conversation
        Low quality:   quick dismissal, session end, regeneration request
    """
    request_id: str
    prompt: str
    response: str
    model: str
    session_id: str
    dwell_time_s: float = 0.0           # Time user spent reading response
    clicked_links: int = 0              # Links clicked in response
    copied_text: bool = False           # Response text was copied
    regenerated: bool = False           # User requested new response
    continued_conversation: bool = False # User sent follow-up message
    session_ended: bool = False         # Session ended after this response
    timestamp: float = field(default_factory=time.time)


def compute_implicit_quality_score(
    feedback: ImplicitFeedback,
    weights: dict = None,
    dwell_baseline_s: float = 10.0,
    max_dwell_s: float = 120.0,
) -> float:
    """
    Compute a quality proxy score from implicit behavioral signals.

    Score = Σ w_i * signal_i  (normalized to [0, 1])

    Signal weights (defaults — tune from explicit feedback calibration):
        copy:        +0.35  (strongest positive signal)
        dwell:       +0.30  (normalized by expected read time)
        continue:    +0.25  (follow-up question = response was useful)
        regenerate:  -0.30  (explicit dissatisfaction)
        session_end: -0.20  (may indicate frustration)

    Args:
        feedback:           ImplicitFeedback object
        weights:            Signal weights (override defaults)
        dwell_baseline_s:   Expected read time for an average response
        max_dwell_s:        Cap for dwell time normalization

    Returns:
        Quality score in [0, 1]
    """
    if weights is None:
        weights = {
            "copy": 0.35,
            "dwell": 0.30,
            "continue": 0.25,
            "regenerate": -0.30,
            "session_end": -0.20,
        }

    score = 0.5  # Prior: neutral

    if feedback.copied_text:
        score += weights.get("copy", 0.35)

    normalized_dwell = min(feedback.dwell_time_s / max(dwell_baseline_s, 1), 1.0)
    score += weights.get("dwell", 0.30) * (normalized_dwell * 2 - 1)

    if feedback.continued_conversation:
        score += weights.get("continue", 0.25)

    if feedback.regenerated:
        score += weights.get("regenerate", -0.30)

    if feedback.session_ended and not feedback.continued_conversation:
        score += weights.get("session_end", -0.20) * 0.5

    return max(0.0, min(1.0, score))


class FeedbackPipeline:
    """
    End-to-end feedback collection, processing, and retraining pipeline.

    Workflow:
        1. Collect explicit + implicit feedback in real-time
        2. Filter: remove spam, duplicates, very short sessions
        3. Score: compute quality signals for implicit feedback
        4. Label: convert to preference pairs for retraining
        5. Buffer: accumulate until retraining threshold is met
        6. Trigger: initiate retraining when buffer is full

    Recommended retraining strategy:
        - Small updates: 500-1000 new preference pairs
        - Continuous fine-tuning (not full retraining)
        - Use DPO or KTO on the accumulated pairs
        - Evaluate on held-out set before deploying
    """

    def __init__(
        self,
        retraining_threshold: int = 1000,
        min_quality_score: float = 0.6,
        max_quality_score_for_rejected: float = 0.4,
    ):
        """
        Args:
            retraining_threshold:            Accumulate this many pairs before retraining
            min_quality_score:               Min score to consider "chosen"
            max_quality_score_for_rejected:  Max score to consider "rejected"
        """
        self.retraining_threshold = retraining_threshold
        self.min_quality_score = min_quality_score
        self.max_quality_score_for_rejected = max_quality_score_for_rejected

        self.explicit_buffer: list[ExplicitFeedback] = []
        self.implicit_buffer: list[ImplicitFeedback] = []
        self.preference_pairs: list[dict] = []
        self.stats = {
            "total_explicit": 0,
            "total_implicit": 0,
            "preference_pairs_collected": 0,
            "retraining_triggers": 0,
        }

    def ingest_explicit(self, feedback: ExplicitFeedback):
        """Ingest explicit feedback and convert to preference pair."""
        self.explicit_buffer.append(feedback)
        self.stats["total_explicit"] += 1

        pair = feedback.to_preference_pair()
        if pair:
            self.preference_pairs.append(pair)
            self.stats["preference_pairs_collected"] += 1
            self._check_retraining_trigger()

    def ingest_implicit(self, feedback: ImplicitFeedback):
        """Ingest implicit feedback and convert high/low quality to preference pairs."""
        self.implicit_buffer.append(feedback)
        self.stats["total_implicit"] += 1

        quality = compute_implicit_quality_score(feedback)

        if quality >= self.min_quality_score:
            self.preference_pairs.append({
                "prompt": feedback.prompt,
                "chosen": feedback.response,
                "quality_score": quality,
                "source": "implicit_positive",
            })
            self.stats["preference_pairs_collected"] += 1
        elif quality <= self.max_quality_score_for_rejected:
            self.preference_pairs.append({
                "prompt": feedback.prompt,
                "rejected": feedback.response,
                "quality_score": quality,
                "source": "implicit_negative",
            })
            self.stats["preference_pairs_collected"] += 1

        self._check_retraining_trigger()

    def _check_retraining_trigger(self):
        """Check if we have enough pairs to trigger retraining."""
        if len(self.preference_pairs) >= self.retraining_threshold:
            self.stats["retraining_triggers"] += 1
            pairs = self.preference_pairs.copy()
            self.preference_pairs = []
            self._trigger_retraining(pairs)

    def _trigger_retraining(self, pairs: list[dict]):
        """Trigger retraining with accumulated preference pairs."""
        complete_pairs = [p for p in pairs if "chosen" in p and "rejected" in p]
        print(f"\n{'='*50}")
        print(f"RETRAINING TRIGGERED")
        print(f"  Total pairs: {len(pairs)}")
        print(f"  Complete pairs (chosen+rejected): {len(complete_pairs)}")
        print(f"  Positive-only: {sum(1 for p in pairs if 'chosen' in p and 'rejected' not in p)}")
        print(f"  Negative-only: {sum(1 for p in pairs if 'rejected' in p and 'chosen' not in p)}")
        print(f"  Recommended: Run DPO or KTO on {len(complete_pairs)} complete pairs")
        print(f"{'='*50}\n")
        return pairs

    def get_training_dataset(self) -> list[dict]:
        """Return accumulated preference pairs for retraining."""
        return [p for p in self.preference_pairs if "chosen" in p and "rejected" in p]

    def get_stats(self) -> dict:
        """Return pipeline statistics."""
        return {
            **self.stats,
            "pending_pairs": len(self.preference_pairs),
            "explicit_in_buffer": len(self.explicit_buffer),
            "implicit_in_buffer": len(self.implicit_buffer),
        }


if __name__ == "__main__":
    print("Feedback Collection and Processing Pipeline")
    print("=" * 50)
    pipeline = FeedbackPipeline(retraining_threshold=5)
    pipeline.ingest_explicit(ExplicitFeedback(
        request_id="r1", prompt="Explain RLHF", response="RLHF is...",
        model="llama3", feedback_type="thumbs_up",
    ))
    pipeline.ingest_explicit(ExplicitFeedback(
        request_id="r2", prompt="Write a poem", response="Roses are red...",
        model="llama3", feedback_type="correction",
        correction="Here's a more creative poem...",
    ))
    pipeline.ingest_implicit(ImplicitFeedback(
        request_id="r3", prompt="How does DPO work?", response="DPO...",
        model="llama3", session_id="s1",
        dwell_time_s=45.0, copied_text=True, continued_conversation=True,
    ))
    pipeline.ingest_implicit(ImplicitFeedback(
        request_id="r4", prompt="Summarize this", response="The text is about...",
        model="llama3", session_id="s2",
        dwell_time_s=2.0, regenerated=True, session_ended=True,
    ))
    print("\nPipeline stats:", pipeline.get_stats())
