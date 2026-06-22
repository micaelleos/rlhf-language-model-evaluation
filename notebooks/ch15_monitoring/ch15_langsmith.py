"""
Chapter 15 — Section 15.3: LLM Observability with LangSmith + W&B + OpenTelemetry
Book: RLHF and Language Model Evaluation

Implements tracing and logging for production LLM systems.
LangSmith provides call tracing, W&B tracks experiments, OpenTelemetry
provides vendor-neutral distributed tracing.

Dependencies: langsmith, wandb, opentelemetry-sdk
"""

import time
import functools
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class InteractionLog:
    """Structured log for a single LLM interaction."""
    request_id: str
    timestamp: float
    prompt: str
    response: str
    model: str
    latency_ms: float
    n_input_tokens: int = 0
    n_output_tokens: int = 0
    quality_score: float | None = None
    user_feedback: str | None = None
    safety_passed: bool = True
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "request_id": self.request_id,
            "timestamp": self.timestamp,
            "model": self.model,
            "latency_ms": self.latency_ms,
            "n_input_tokens": self.n_input_tokens,
            "n_output_tokens": self.n_output_tokens,
            "quality_score": self.quality_score,
            "user_feedback": self.user_feedback,
            "safety_passed": self.safety_passed,
            **self.metadata,
        }


# --- LangSmith Tracing ---

def traceable(name: str = None, tags: list[str] = None):
    """
    Decorator for LangSmith tracing.

    LangSmith provides a web UI to inspect all LLM calls:
    inputs, outputs, latency, and nested chains.

    Usage:
        @traceable(name="rlhf_eval", tags=["production"])
        def evaluate_response(prompt: str, response: str) -> float:
            ...

    Requires: LANGCHAIN_API_KEY environment variable
    """
    def decorator(func):
        try:
            from langsmith import traceable as ls_traceable
            traced_fn = ls_traceable(name=name or func.__name__, tags=tags or [])(func)

            @functools.wraps(func)
            def wrapper(*args, **kwargs):
                return traced_fn(*args, **kwargs)
            return wrapper
        except ImportError:
            @functools.wraps(func)
            def wrapper(*args, **kwargs):
                return func(*args, **kwargs)
            return wrapper

    return decorator


@traceable(name="llm_generate", tags=["inference"])
def traced_generate(model_fn: Callable, prompt: str, **kwargs) -> str:
    """Example of a traced LLM generation function."""
    return model_fn(prompt, **kwargs)


# --- Weights & Biases Experiment Tracking ---

class WandBExperimentTracker:
    """
    W&B tracker for RLHF training and evaluation experiments.

    Logs:
        - Training metrics (loss, reward, KL divergence)
        - Evaluation metrics (benchmark scores, quality scores)
        - Hyperparameters
        - Model artifacts
    """

    def __init__(
        self,
        project: str,
        run_name: str,
        config: dict = None,
        tags: list[str] = None,
    ):
        """
        Initialize W&B run.

        Args:
            project:   W&B project name
            run_name:  Name for this specific run
            config:    Hyperparameters to log
            tags:      Tags for filtering in W&B UI
        """
        try:
            import wandb
            self.run = wandb.init(
                project=project,
                name=run_name,
                config=config or {},
                tags=tags or [],
            )
            self.wandb = wandb
            self._active = True
        except ImportError:
            print("W&B not available. Metrics will be logged locally only.")
            self._active = False
            self.run = None

    def log_training_metrics(self, metrics: dict, step: int):
        """Log RLHF training metrics."""
        if self._active:
            self.wandb.log(metrics, step=step)
        else:
            print(f"[Step {step}] {metrics}")

    def log_evaluation(self, eval_results: dict, epoch: int = None):
        """Log evaluation benchmark results."""
        prefixed = {f"eval/{k}": v for k, v in eval_results.items()}
        if self._active:
            log_kwargs = {"step": epoch} if epoch is not None else {}
            self.wandb.log(prefixed, **log_kwargs)

    def log_examples(self, examples: list[dict], table_name: str = "examples"):
        """Log prompt-response examples as a W&B Table."""
        if not self._active:
            return
        columns = list(examples[0].keys()) if examples else []
        table = self.wandb.Table(columns=columns)
        for ex in examples:
            table.add_data(*[ex[c] for c in columns])
        self.wandb.log({table_name: table})

    def finish(self):
        """Mark run as complete."""
        if self._active and self.run:
            self.run.finish()


# --- OpenTelemetry Distributed Tracing ---

def setup_opentelemetry(
    service_name: str = "llm-service",
    exporter_endpoint: str = "http://localhost:4317",
):
    """
    Configure OpenTelemetry for distributed LLM request tracing.

    OpenTelemetry provides vendor-neutral tracing compatible with
    Jaeger, Zipkin, Datadog, and other backends.

    Args:
        service_name:       Name shown in trace waterfall
        exporter_endpoint:  OTLP gRPC endpoint

    Returns:
        Configured tracer
    """
    try:
        from opentelemetry import trace
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        from opentelemetry.sdk.resources import Resource

        resource = Resource.create({"service.name": service_name})
        provider = TracerProvider(resource=resource)

        try:
            from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
            exporter = OTLPSpanExporter(endpoint=exporter_endpoint)
            provider.add_span_processor(BatchSpanProcessor(exporter))
        except ImportError:
            pass

        trace.set_tracer_provider(provider)
        return trace.get_tracer(service_name)

    except ImportError:
        print("OpenTelemetry not available. Tracing disabled.")
        return None


class OTelTracedLLM:
    """
    LLM wrapper with OpenTelemetry span tracing.

    Each request creates a span with:
        - Input/output tokens
        - Latency
        - Model name
        - Safety check results
    """

    def __init__(self, model_fn: Callable, tracer, model_name: str = "llm"):
        self.model_fn = model_fn
        self.tracer = tracer
        self.model_name = model_name

    def generate(self, prompt: str, **kwargs) -> str:
        """Generate with OpenTelemetry span."""
        if self.tracer is None:
            return self.model_fn(prompt, **kwargs)

        with self.tracer.start_as_current_span("llm.generate") as span:
            span.set_attribute("llm.model", self.model_name)
            span.set_attribute("llm.prompt_length", len(prompt))
            span.set_attribute("llm.temperature", kwargs.get("temperature", 1.0))

            start = time.time()
            response = self.model_fn(prompt, **kwargs)
            latency_ms = (time.time() - start) * 1000

            span.set_attribute("llm.response_length", len(response))
            span.set_attribute("llm.latency_ms", latency_ms)

        return response


if __name__ == "__main__":
    print("LLM Observability Stack")
    print("=" * 50)
    print("\nThree layers of observability:")
    print("  1. LangSmith:      Call-level tracing (inputs, outputs, chains)")
    print("  2. W&B:            Experiment tracking (training metrics, evals)")
    print("  3. OpenTelemetry:  Distributed tracing (cross-service spans)")
    print("\nInteractionLog fields:")
    log = InteractionLog(
        request_id="abc123",
        timestamp=time.time(),
        prompt="What is RLHF?",
        response="RLHF stands for...",
        model="llama3-8b",
        latency_ms=342.5,
    )
    for k, v in log.to_dict().items():
        print(f"  {k}: {v}")
