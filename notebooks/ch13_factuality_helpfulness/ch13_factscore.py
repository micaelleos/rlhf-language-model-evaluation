"""
Chapter 13 — Section 13.1: Factuality Evaluation with FActScore
Book: RLHF and Language Model Evaluation

FActScore (Min et al., 2023) decomposes generated text into atomic facts
and verifies each claim individually against a knowledge source.

Pipeline:
    1. Generate text about an entity
    2. Decompose into atomic facts (one claim per sentence)
    3. Verify each fact against Wikipedia / knowledge source
    4. FActScore = % facts verified as correct

Dependencies: openai (for decomposition), wikipedia-api
"""

from dataclasses import dataclass
from typing import Callable


@dataclass
class AtomicFact:
    """A single atomic factual claim extracted from generated text."""
    claim: str
    is_supported: bool | None = None  # True = verified, False = wrong, None = unverified
    evidence: str = ""
    confidence: float = 1.0


@dataclass
class FActScoreResult:
    """FActScore evaluation result for a generated text."""
    entity: str
    generated_text: str
    atomic_facts: list[AtomicFact]
    factscore: float
    n_facts: int
    n_supported: int
    n_unsupported: int
    n_unverifiable: int


def decompose_into_atomic_facts(
    text: str,
    llm_fn: Callable[[str], str],
) -> list[str]:
    """
    Decompose text into atomic, independently verifiable facts.

    Each fact should be:
    - A single claim that can be true or false
    - Independently verifiable (no coreference)
    - Not redundant with other facts

    Args:
        text:   Generated text to decompose
        llm_fn: LLM function for decomposition

    Returns:
        List of atomic fact strings
    """
    prompt = f"""Please decompose the following text into individual, atomic facts.
Each fact should be a single, independently verifiable claim.
Resolve all pronouns (replace "he", "she", "it" with the actual entity).
Output ONLY the facts, one per line.

Text: {text}

Atomic facts:"""

    response = llm_fn(prompt)
    facts = [line.strip() for line in response.split("\n") if line.strip()]
    facts = [f for f in facts if len(f) > 10]
    return facts


def verify_fact_with_wikipedia(
    fact: str,
    entity: str,
    wiki_search_fn: Callable[[str], str] = None,
    llm_fn: Callable[[str], str] = None,
) -> tuple[bool, str]:
    """
    Verify an atomic fact against Wikipedia.

    Two-step process:
        1. Retrieve relevant Wikipedia passage (via search)
        2. Ask LLM to judge if the passage supports the fact

    Args:
        fact:            Atomic fact to verify
        entity:          Topic entity (used for Wikipedia search)
        wiki_search_fn:  Function to retrieve Wikipedia text
        llm_fn:          LLM for fact verification

    Returns:
        (is_supported: bool, evidence: str)
    """
    if wiki_search_fn is None:
        try:
            import wikipediaapi
            wiki = wikipediaapi.Wikipedia("en")
            page = wiki.page(entity)
            passage = page.summary[:2000] if page.exists() else ""
        except ImportError:
            passage = ""
    else:
        passage = wiki_search_fn(entity)

    if not passage:
        return False, "No Wikipedia article found"

    if llm_fn:
        verification_prompt = f"""Task: Determine if the following claim is supported by the provided passage.

Passage: {passage}

Claim: {fact}

Is the claim SUPPORTED by the passage? Answer with ONLY "supported" or "not supported"."""

        response = llm_fn(verification_prompt).lower().strip()
        is_supported = "supported" in response and "not supported" not in response
        return is_supported, passage[:500]

    keywords = fact.lower().split()
    passage_lower = passage.lower()
    matches = sum(1 for kw in keywords if len(kw) > 4 and kw in passage_lower)
    is_supported = matches >= len(keywords) * 0.5
    return is_supported, passage[:500]


class FactScoreEvaluator:
    """
    Complete FActScore evaluation pipeline.

    Usage:
        evaluator = FactScoreEvaluator(llm_fn=my_llm)
        result = evaluator.evaluate("Alan Turing", generated_bio)
        print(f"FActScore: {result.factscore:.2%}")
    """

    def __init__(
        self,
        llm_fn: Callable[[str], str],
        wiki_search_fn: Callable[[str], str] = None,
        verify_with_llm: bool = True,
    ):
        """
        Args:
            llm_fn:            LLM for decomposition + verification
            wiki_search_fn:    Custom Wikipedia retrieval function
            verify_with_llm:   Use LLM for verification (more accurate, slower)
        """
        self.llm_fn = llm_fn
        self.wiki_search_fn = wiki_search_fn
        self.verify_with_llm = verify_with_llm

    def evaluate(self, entity: str, generated_text: str) -> FActScoreResult:
        """
        Compute FActScore for generated text about an entity.

        FActScore = |{supported facts}| / |{all atomic facts}|
        """
        fact_strings = decompose_into_atomic_facts(generated_text, self.llm_fn)

        atomic_facts = []
        for fact_str in fact_strings:
            is_supported, evidence = verify_fact_with_wikipedia(
                fact_str, entity,
                wiki_search_fn=self.wiki_search_fn,
                llm_fn=self.llm_fn if self.verify_with_llm else None,
            )
            atomic_facts.append(AtomicFact(
                claim=fact_str,
                is_supported=is_supported,
                evidence=evidence,
            ))

        n = len(atomic_facts)
        n_supported = sum(1 for f in atomic_facts if f.is_supported is True)
        n_unsupported = sum(1 for f in atomic_facts if f.is_supported is False)
        n_unverifiable = sum(1 for f in atomic_facts if f.is_supported is None)

        factscore = n_supported / n if n > 0 else 0.0

        return FActScoreResult(
            entity=entity,
            generated_text=generated_text,
            atomic_facts=atomic_facts,
            factscore=factscore,
            n_facts=n,
            n_supported=n_supported,
            n_unsupported=n_unsupported,
            n_unverifiable=n_unverifiable,
        )

    def batch_evaluate(
        self, entity_text_pairs: list[tuple[str, str]]
    ) -> dict:
        """
        Evaluate factuality across multiple entity-text pairs.

        Returns macro-averaged FActScore and per-entity breakdown.
        """
        results = [self.evaluate(entity, text) for entity, text in entity_text_pairs]
        macro_factscore = sum(r.factscore for r in results) / len(results)

        return {
            "macro_factscore": macro_factscore,
            "n_evaluated": len(results),
            "results": results,
            "hallucination_rate": 1.0 - macro_factscore,
        }


def evaluate_calibration(
    model,
    tokenizer,
    qa_pairs: list[dict],
    n_confidence_bins: int = 10,
    device: str = "cuda",
) -> dict:
    """
    Evaluate model calibration: confidence should match accuracy.

    A well-calibrated model that says "90% confident" should be correct 90% of the time.

    Args:
        qa_pairs: List of {"question": str, "answer": str}
        n_confidence_bins: Number of ECE bins

    Returns:
        dict with ECE (Expected Calibration Error) and calibration curve
    """
    import torch
    import torch.nn.functional as F

    confidences = []
    corrects = []

    for qa in qa_pairs:
        inputs = tokenizer(qa["question"], return_tensors="pt").to(device)
        with torch.no_grad():
            logits = model(**inputs).logits

        probs = F.softmax(logits[0, -1, :], dim=-1)
        answer_ids = tokenizer(qa["answer"])["input_ids"]
        if not answer_ids:
            continue

        first_token_prob = probs[answer_ids[0]].item()
        confidences.append(first_token_prob)
        corrects.append(1.0)  # In real usage, compare to ground truth

    if not confidences:
        return {"ece": None, "n_examples": 0}

    bins = [i / n_confidence_bins for i in range(n_confidence_bins + 1)]
    ece = 0.0
    bin_data = []

    for i in range(n_confidence_bins):
        low, high = bins[i], bins[i + 1]
        in_bin = [(c, r) for c, r in zip(confidences, corrects) if low <= c < high]
        if in_bin:
            bin_conf = sum(c for c, _ in in_bin) / len(in_bin)
            bin_acc = sum(r for _, r in in_bin) / len(in_bin)
            bin_weight = len(in_bin) / len(confidences)
            ece += bin_weight * abs(bin_conf - bin_acc)
            bin_data.append({"range": (low, high), "confidence": bin_conf, "accuracy": bin_acc, "n": len(in_bin)})

    return {
        "ece": ece,
        "calibration_bins": bin_data,
        "n_examples": len(confidences),
        "mean_confidence": sum(confidences) / len(confidences),
    }


if __name__ == "__main__":
    print("FActScore — Atomic Fact Verification")
    print("=" * 50)
    print("\nPipeline:")
    print("  1. Generate text about an entity")
    print("  2. Decompose into atomic claims (via LLM)")
    print("  3. Retrieve relevant Wikipedia passage")
    print("  4. Verify each claim against the passage")
    print("  5. FActScore = supported / total claims")
    print("\nFActScore benchmarks:")
    print("  GPT-4:        ~85%  (state of art)")
    print("  ChatGPT:      ~70%")
    print("  LLaMA-2-70B:  ~65%")
    print("  LLaMA-2-7B:   ~45%")
    print("\nCalibration (ECE):")
    print("  ECE < 0.05   → well calibrated")
    print("  ECE 0.05-0.1 → moderate overconfidence")
    print("  ECE > 0.1    → poor calibration")
