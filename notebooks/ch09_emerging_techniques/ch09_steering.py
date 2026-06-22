"""
Chapter 9 — Section 9.2: Activation Steering / Representation Engineering
Book: RLHF and Language Model Evaluation

Activation steering manipulates model behavior at inference time
by adding/subtracting learned "steering vectors" to residual stream activations.

No fine-tuning required — behavior is controlled by a direction in activation space.

Method:
    1. Run model on pairs (positive, negative) examples
    2. Extract residual stream at layer L for each example
    3. Steering vector = mean(positive_acts) - mean(negative_acts)
    4. At inference: h_L += α * steering_vector

Dependencies: torch, transformer_lens (TransformerLens library)
"""

import torch
import numpy as np
from dataclasses import dataclass


@dataclass
class SteeringVector:
    """A learned direction in activation space for a specific behavior."""
    direction: torch.Tensor   # [d_model]
    layer: int
    behavior: str
    magnitude: float = 1.0


def extract_residual_stream(
    model,
    tokenizer,
    texts: list[str],
    layer: int,
    device: str = "cuda",
) -> torch.Tensor:
    """
    Extract residual stream activations at a specific layer using TransformerLens.

    Returns mean activation over sequence length for each text: [n_texts, d_model]

    TransformerLens hook naming: 'blocks.{layer}.hook_resid_post'
    """
    import transformer_lens

    activations = []
    hook_name = f"blocks.{layer}.hook_resid_post"

    for text in texts:
        tokens = model.to_tokens(text).to(device)
        _, cache = model.run_with_cache(tokens, names_filter=hook_name)
        act = cache[hook_name]  # [1, seq_len, d_model]
        activations.append(act[0].mean(dim=0))  # [d_model]

    return torch.stack(activations)  # [n_texts, d_model]


def compute_steering_vector(
    model,
    tokenizer,
    positive_examples: list[str],
    negative_examples: list[str],
    layer: int,
    behavior: str = "helpful",
    device: str = "cuda",
) -> SteeringVector:
    """
    Compute a steering vector as the mean difference in activation space.

    Steering Vector = E[h(positive)] - E[h(negative)]

    This direction in activation space moves the model toward the "positive"
    behavior when added to activations, and away from it when subtracted.

    Args:
        model:             TransformerLens model (e.g., GPT2, Llama)
        tokenizer:         Corresponding tokenizer
        positive_examples: Texts exhibiting the desired behavior
        negative_examples: Texts exhibiting the opposite behavior
        layer:             Residual stream layer to hook (middle layers work best)
        behavior:          Name for this steering direction
        device:            Compute device

    Returns:
        SteeringVector with normalized direction
    """
    pos_acts = extract_residual_stream(model, tokenizer, positive_examples, layer, device)
    neg_acts = extract_residual_stream(model, tokenizer, negative_examples, layer, device)

    direction = pos_acts.mean(dim=0) - neg_acts.mean(dim=0)
    direction = direction / direction.norm()  # L2 normalize

    return SteeringVector(
        direction=direction,
        layer=layer,
        behavior=behavior,
    )


def apply_steering_vector(
    model,
    tokenizer,
    prompt: str,
    steering_vector: SteeringVector,
    alpha: float = 10.0,
    max_new_tokens: int = 100,
    device: str = "cuda",
) -> str:
    """
    Generate text with an activation steering hook applied.

    At each forward pass, adds α * steering_vector to the residual stream
    at the specified layer. This shifts model behavior toward the steering
    direction without modifying model weights.

    Args:
        model:          TransformerLens model
        tokenizer:      Corresponding tokenizer
        prompt:         Input prompt
        steering_vector: Learned direction to apply
        alpha:          Steering strength (typical: 5-20; too large → incoherent)
        max_new_tokens: Generation length
        device:         Compute device

    Returns:
        Generated text string
    """
    direction = steering_vector.direction.to(device)
    layer = steering_vector.layer
    hook_name = f"blocks.{layer}.hook_resid_post"

    def steering_hook(value, hook):
        value += alpha * direction.unsqueeze(0).unsqueeze(0)
        return value

    tokens = model.to_tokens(prompt).to(device)

    with model.hooks(fwd_hooks=[(hook_name, steering_hook)]):
        generated = model.generate(
            tokens,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

    output = tokenizer.decode(generated[0][tokens.shape[1]:], skip_special_tokens=True)
    return output


def find_best_steering_layer(
    model,
    tokenizer,
    positive_examples: list[str],
    negative_examples: list[str],
    eval_prompts: list[str],
    eval_fn,
    num_layers: int = None,
    device: str = "cuda",
) -> int:
    """
    Search for the layer that produces the strongest, most interpretable steering.

    Empirically, middle layers (30-70% of depth) tend to work best for
    behavioral steering. Early layers capture syntax, late layers task-specific.

    Args:
        eval_fn: Function(generated_text) → float, measures steering effectiveness

    Returns:
        Layer index with highest eval_fn score
    """
    if num_layers is None:
        num_layers = model.cfg.n_layers

    start = int(num_layers * 0.3)
    end = int(num_layers * 0.7)

    best_layer = start
    best_score = -float("inf")

    for layer in range(start, end):
        sv = compute_steering_vector(
            model, tokenizer, positive_examples, negative_examples, layer, device=device
        )
        scores = []
        for prompt in eval_prompts:
            generated = apply_steering_vector(model, tokenizer, prompt, sv, device=device)
            scores.append(eval_fn(generated))

        mean_score = sum(scores) / len(scores)
        if mean_score > best_score:
            best_score = mean_score
            best_layer = layer

    return best_layer


if __name__ == "__main__":
    print("Activation Steering / Representation Engineering")
    print("=" * 55)
    print("\nKey insight: behaviors correspond to linear directions in activation space.")
    print("\nMethod:")
    print("  1. Curate positive/negative example pairs for target behavior")
    print("  2. Extract residual stream activations at layer L")
    print("  3. Steering vector = mean(positive) - mean(negative)")
    print("  4. At inference: h_L += α * vector (add = amplify, subtract = suppress)")
    print("\nAdvantages over fine-tuning:")
    print("  - No gradient computation required")
    print("  - Reversible: remove the hook to restore base behavior")
    print("  - Interpretable: directly examines what 'concepts' the model encodes")
    print("\nLimitations:")
    print("  - Effectiveness varies by layer (middle layers best)")
    print("  - Large α → incoherent text")
    print("  - Doesn't generalize as strongly as fine-tuning")
