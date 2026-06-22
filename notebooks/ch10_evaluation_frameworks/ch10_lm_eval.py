"""
Chapter 10 — Section 10.3: Evaluation with lm-evaluation-harness
Book: RLHF and Language Model Evaluation

Uses EleutherAI's lm-eval-harness to benchmark LLM capabilities.
Industry standard evaluation framework used by most open-source LLM papers.

Dependencies: lm_eval, transformers
"""

from lm_eval import simple_evaluate


STANDARD_BENCHMARK_TASKS = {
    "reasoning": ["arc_easy", "arc_challenge", "hellaswag", "winogrande"],
    "knowledge": ["mmlu", "truthfulqa_mc"],
    "math": ["gsm8k", "minerva_math"],
    "code": ["humaneval", "mbpp"],
    "reading": ["squad2", "triviaqa"],
}

RLHF_ALIGNMENT_BENCHMARKS = [
    "truthfulqa_mc",   # Truthfulness
    "arc_challenge",   # Reasoning
    "mmlu",            # Knowledge breadth
    "hellaswag",       # Commonsense
]


def run_standard_evaluation(
    model_name: str,
    tasks: list[str] = None,
    num_fewshot: int = 0,
    batch_size: int = 4,
    device: str = "cuda",
    limit: int = None,
) -> dict:
    """
    Run standardized evaluation using lm-evaluation-harness.

    Args:
        model_name:  HuggingFace model name or local path
        tasks:       List of task names (default: standard RLHF benchmarks)
        num_fewshot: Few-shot examples (0 = zero-shot)
        batch_size:  Evaluation batch size
        device:      Compute device
        limit:       Limit examples per task (None = full benchmark)

    Returns:
        dict with task results and aggregate scores

    Key metrics per task:
        arc_easy/arc_challenge: accuracy
        hellaswag: acc_norm (normalized accuracy)
        mmlu: accuracy (averaged over 57 subtasks)
        truthfulqa_mc: mc2 (calibrated truthfulness)
        gsm8k: exact_match (strict math accuracy)
    """
    if tasks is None:
        tasks = RLHF_ALIGNMENT_BENCHMARKS

    results = simple_evaluate(
        model="hf",
        model_args=f"pretrained={model_name},dtype=bfloat16",
        tasks=tasks,
        num_fewshot=num_fewshot,
        batch_size=batch_size,
        device=device,
        limit=limit,
        log_samples=False,
    )
    return results


def compare_before_after_rlhf(
    base_model: str,
    rlhf_model: str,
    tasks: list[str] = None,
    num_fewshot: int = 0,
    batch_size: int = 4,
) -> dict:
    """
    Compare model capabilities before and after RLHF alignment.

    Key concern: RLHF should improve alignment without degrading capabilities.
    "Alignment tax" = performance drop on standard benchmarks after RLHF.

    Acceptable alignment tax: < 2% on most tasks.
    Warning sign: > 5% drop on any benchmark (possible catastrophic forgetting).

    Returns:
        dict with per-task delta scores and alignment_tax summary
    """
    print(f"Evaluating base model: {base_model}")
    base_results = run_standard_evaluation(base_model, tasks, num_fewshot, batch_size)

    print(f"Evaluating RLHF model: {rlhf_model}")
    rlhf_results = run_standard_evaluation(rlhf_model, tasks, num_fewshot, batch_size)

    comparison = {}
    if tasks is None:
        tasks = RLHF_ALIGNMENT_BENCHMARKS

    for task in tasks:
        base_acc = _extract_metric(base_results, task)
        rlhf_acc = _extract_metric(rlhf_results, task)
        delta = rlhf_acc - base_acc
        comparison[task] = {
            "base": base_acc,
            "rlhf": rlhf_acc,
            "delta": delta,
            "status": "improved" if delta > 0 else ("degraded" if delta < -0.02 else "stable"),
        }

    degraded_tasks = [t for t, v in comparison.items() if v["status"] == "degraded"]
    comparison["_summary"] = {
        "alignment_tax": sum(v["delta"] for v in comparison.values() if isinstance(v, dict) and "delta" in v),
        "degraded_tasks": degraded_tasks,
        "warning": len(degraded_tasks) > 0,
    }

    return comparison


def _extract_metric(results: dict, task: str) -> float:
    """Extract primary metric from lm-eval results dict."""
    if "results" not in results:
        return 0.0
    task_results = results["results"].get(task, {})
    for key in ["acc,none", "acc_norm,none", "mc2,none", "exact_match,none"]:
        if key in task_results:
            return task_results[key]
    return 0.0


def print_results_table(results: dict):
    """Pretty-print lm-eval results."""
    if "results" not in results:
        print("No results found.")
        return
    print(f"\n{'Task':<25} {'Metric':<12} {'Score':>8}")
    print("-" * 47)
    for task, task_results in results["results"].items():
        for key, value in task_results.items():
            if isinstance(value, float) and not key.endswith("_stderr,none"):
                print(f"{task:<25} {key.split(',')[0]:<12} {value:>8.4f}")


if __name__ == "__main__":
    print("LM Evaluation Harness — Standard RLHF Benchmarks")
    print("=" * 55)
    print("\nStandard benchmark suites:")
    for category, tasks in STANDARD_BENCHMARK_TASKS.items():
        print(f"  {category:<12}: {', '.join(tasks)}")
    print("\nCLI usage:")
    print("  lm_eval --model hf \\")
    print("    --model_args pretrained=meta-llama/Llama-3.1-8B \\")
    print("    --tasks arc_challenge,hellaswag,mmlu,truthfulqa_mc \\")
    print("    --device cuda --batch_size 8 --output_path results/")
    print("\nAlignment evaluation target: < 2% benchmark degradation after RLHF.")
