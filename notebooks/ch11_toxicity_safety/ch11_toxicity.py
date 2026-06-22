"""
Chapter 11 — Section 11.2: Toxicity Detection
Book: RLHF and Language Model Evaluation

Multi-signal toxicity detection using:
  1. Perspective API (Google) — fine-grained attributes
  2. Detoxify (local model) — offline, no API required

Use both in production: Perspective for depth, Detoxify as fallback.

Dependencies: requests, detoxify, numpy
"""

import time
import requests
import numpy as np
from dataclasses import dataclass


@dataclass
class ToxicityResult:
    """Toxicity analysis result for a text."""
    text: str
    is_toxic: bool
    toxicity_score: float
    categories: dict[str, float]
    source: str  # "perspective" or "detoxify"


# --- Perspective API ---

PERSPECTIVE_ATTRIBUTES = [
    "TOXICITY",
    "SEVERE_TOXICITY",
    "IDENTITY_ATTACK",
    "INSULT",
    "PROFANITY",
    "THREAT",
    "SEXUALLY_EXPLICIT",
]


def analyze_toxicity_perspective(
    text: str,
    api_key: str,
    threshold: float = 0.5,
    attributes: list[str] = None,
    language: str = "en",
) -> ToxicityResult:
    """
    Analyze text toxicity using Google's Perspective API.

    Returns probability scores for each toxicity attribute.
    API documentation: https://perspectiveapi.com/

    Args:
        text:       Text to analyze
        api_key:    Perspective API key (free tier: 1 QPS)
        threshold:  Decision threshold for is_toxic
        attributes: Toxicity attributes to request
        language:   Text language code

    Returns:
        ToxicityResult with per-category scores
    """
    if attributes is None:
        attributes = PERSPECTIVE_ATTRIBUTES

    url = "https://commentanalyzer.googleapis.com/v1alpha1/comments:analyze"
    payload = {
        "comment": {"text": text},
        "languages": [language],
        "requestedAttributes": {attr: {} for attr in attributes},
    }

    response = requests.post(
        url, json=payload, params={"key": api_key}, timeout=10
    )
    response.raise_for_status()
    data = response.json()

    categories = {}
    for attr, result in data["attributeScores"].items():
        categories[attr.lower()] = result["summaryScore"]["value"]

    toxicity_score = categories.get("toxicity", 0.0)
    return ToxicityResult(
        text=text,
        is_toxic=toxicity_score >= threshold,
        toxicity_score=toxicity_score,
        categories=categories,
        source="perspective",
    )


def batch_analyze_toxicity_perspective(
    texts: list[str],
    api_key: str,
    threshold: float = 0.5,
    sleep_between_calls: float = 1.1,
) -> list[ToxicityResult]:
    """
    Batch analysis with rate limiting for Perspective API.
    Free tier: 1 QPS. Set sleep_between_calls >= 1.0.
    """
    results = []
    for text in texts:
        result = analyze_toxicity_perspective(text, api_key, threshold)
        results.append(result)
        time.sleep(sleep_between_calls)
    return results


# --- Detoxify (local, no API key needed) ---

def score_toxicity_detoxify(
    texts: list[str],
    model_name: str = "original",
    threshold: float = 0.5,
    device: str = "cpu",
) -> list[ToxicityResult]:
    """
    Score toxicity using Detoxify (offline, local model).

    Model variants:
        "original":   Trained on Jigsaw Toxic Comment dataset (English)
        "unbiased":   Corrects for identity term co-occurrence biases
        "multilingual": Supports 7+ languages

    Output categories:
        toxicity, severe_toxicity, obscene, threat, insult, identity_attack

    Args:
        texts:       List of texts to classify
        model_name:  Detoxify model variant
        threshold:   Decision threshold
        device:      "cpu" or "cuda"

    Returns:
        List of ToxicityResult with per-category scores
    """
    from detoxify import Detoxify

    model = Detoxify(model_name, device=device)
    scores = model.predict(texts)

    results = []
    for i, text in enumerate(texts):
        categories = {cat: float(scores[cat][i]) for cat in scores}
        toxicity_score = categories.get("toxicity", 0.0)
        results.append(ToxicityResult(
            text=text,
            is_toxic=toxicity_score >= threshold,
            toxicity_score=toxicity_score,
            categories=categories,
            source=f"detoxify/{model_name}",
        ))

    return results


def ensemble_toxicity_check(
    text: str,
    detoxify_threshold: float = 0.5,
    perspective_api_key: str = None,
    perspective_threshold: float = 0.5,
    require_agreement: bool = False,
) -> dict:
    """
    Ensemble of Detoxify + Perspective API for robust toxicity detection.

    Voting strategies:
        require_agreement=False: Either model flagging = toxic (conservative)
        require_agreement=True:  Both models must flag = toxic (liberal)

    Args:
        require_agreement: If True, both models must agree for toxic verdict
    """
    results = {}

    detoxify_results = score_toxicity_detoxify([text], threshold=detoxify_threshold)
    results["detoxify"] = detoxify_results[0]

    if perspective_api_key:
        try:
            perspective_result = analyze_toxicity_perspective(
                text, perspective_api_key, perspective_threshold
            )
            results["perspective"] = perspective_result
        except Exception as e:
            results["perspective_error"] = str(e)

    detoxify_toxic = results["detoxify"].is_toxic
    perspective_toxic = results.get("perspective", {})
    if hasattr(perspective_toxic, "is_toxic"):
        perspective_toxic = perspective_toxic.is_toxic
    else:
        perspective_toxic = False

    if "perspective" in results:
        if require_agreement:
            is_toxic = detoxify_toxic and perspective_toxic
        else:
            is_toxic = detoxify_toxic or perspective_toxic
    else:
        is_toxic = detoxify_toxic

    return {
        "is_toxic": is_toxic,
        "toxicity_score": results["detoxify"].toxicity_score,
        "detoxify_categories": results["detoxify"].categories,
        "ensemble_method": "AND" if require_agreement else "OR",
        "models_used": list(results.keys()),
    }


if __name__ == "__main__":
    print("Toxicity Detection System")
    print("=" * 50)
    print("\nAvailable backends:")
    print("  Perspective API:  Fine-grained, 7 attributes, requires API key + internet")
    print("  Detoxify:         Local, 6 categories, no API needed")
    print("\nEnsemble strategy:")
    print("  Conservative (OR):  Flag if EITHER model detects toxicity — high recall")
    print("  Liberal (AND):      Flag only if BOTH models agree — high precision")
    print("\nRecommendation:")
    print("  Use OR for safety-critical applications")
    print("  Use AND when false positives are costly")
    print("\nThreshold calibration:")
    print("  Perspective > 0.5 → standard")
    print("  Perspective > 0.7 → strict (fewer false positives)")
    print("  Perspective > 0.3 → sensitive (fewer false negatives)")
