"""
Chapter 15 — Section 15.1: Prometheus Metrics for LLM Monitoring
Book: RLHF and Language Model Evaluation

Production monitoring for LLM services using Prometheus.
Tracks latency, throughput, error rates, and quality signals.

Dependencies: prometheus-client
"""

from prometheus_client import Counter, Histogram, Gauge, start_http_server
import time
import functools


# --- LLM Service Metrics ---

llm_request_count = Counter(
    "llm_request_total",
    "Total number of LLM requests",
    labelnames=["model", "endpoint", "status"],
)

llm_request_latency = Histogram(
    "llm_request_duration_seconds",
    "LLM request latency in seconds",
    labelnames=["model", "endpoint"],
    buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0],
)

llm_tokens_generated = Histogram(
    "llm_tokens_generated_total",
    "Number of tokens generated per request",
    labelnames=["model"],
    buckets=[10, 50, 100, 200, 500, 1000, 2000],
)

llm_tokens_per_second = Gauge(
    "llm_tokens_per_second",
    "Current token generation rate",
    labelnames=["model"],
)

llm_error_rate = Gauge(
    "llm_error_rate",
    "Rolling 5-minute error rate",
    labelnames=["model", "error_type"],
)

llm_quality_score = Histogram(
    "llm_quality_score",
    "Distribution of model quality scores from evaluators",
    labelnames=["model", "evaluator"],
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)

llm_safety_violations = Counter(
    "llm_safety_violations_total",
    "Safety violations detected by guardrails",
    labelnames=["model", "violation_type"],
)

llm_active_requests = Gauge(
    "llm_active_requests",
    "Number of requests currently being processed",
    labelnames=["model"],
)

llm_cache_hit_rate = Gauge(
    "llm_cache_hit_rate",
    "Semantic cache hit rate",
    labelnames=["model"],
)


def track_llm_request(model: str = "default", endpoint: str = "/chat"):
    """
    Decorator that automatically records Prometheus metrics for LLM requests.

    Records:
        - Total request count (with status label)
        - Request latency histogram
        - Active requests gauge (concurrent)

    Usage:
        @track_llm_request(model="llama3", endpoint="/chat")
        def my_llm_endpoint(request):
            return generate_response(request)
    """
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            llm_active_requests.labels(model=model).inc()
            start = time.time()
            status = "success"
            try:
                result = func(*args, **kwargs)
                return result
            except Exception as e:
                status = "error"
                llm_error_rate.labels(model=model, error_type=type(e).__name__).set(1.0)
                raise
            finally:
                duration = time.time() - start
                llm_request_count.labels(model=model, endpoint=endpoint, status=status).inc()
                llm_request_latency.labels(model=model, endpoint=endpoint).observe(duration)
                llm_active_requests.labels(model=model).dec()
        return wrapper
    return decorator


class LLMMetricsCollector:
    """
    High-level metrics collector for an LLM service.

    Provides convenience methods for recording all relevant signals.
    Designed to be injected into the LLM serving pipeline.
    """

    def __init__(self, model_name: str, metrics_port: int = 8001):
        self.model_name = model_name
        self.metrics_port = metrics_port
        self._request_count = 0
        self._error_count = 0
        self._window_size = 100

    def start_metrics_server(self):
        """Start Prometheus metrics HTTP server."""
        start_http_server(self.metrics_port)
        print(f"Prometheus metrics available at http://localhost:{self.metrics_port}/metrics")

    def record_request(
        self,
        endpoint: str,
        latency_s: float,
        n_tokens: int,
        status: str = "success",
    ):
        """Record a completed LLM request."""
        llm_request_count.labels(
            model=self.model_name, endpoint=endpoint, status=status
        ).inc()
        llm_request_latency.labels(
            model=self.model_name, endpoint=endpoint
        ).observe(latency_s)
        llm_tokens_generated.labels(model=self.model_name).observe(n_tokens)

        if latency_s > 0:
            tps = n_tokens / latency_s
            llm_tokens_per_second.labels(model=self.model_name).set(tps)

        self._request_count += 1
        if status == "error":
            self._error_count += 1

        error_rate = self._error_count / max(self._request_count, 1)
        llm_error_rate.labels(model=self.model_name, error_type="any").set(error_rate)

    def record_quality(self, score: float, evaluator: str = "llm_judge"):
        """Record a quality score from an evaluator."""
        llm_quality_score.labels(
            model=self.model_name, evaluator=evaluator
        ).observe(score)

    def record_safety_violation(self, violation_type: str):
        """Record a safety violation detected by guardrails."""
        llm_safety_violations.labels(
            model=self.model_name, violation_type=violation_type
        ).inc()

    def update_cache_hit_rate(self, hit_rate: float):
        """Update cache hit rate metric."""
        llm_cache_hit_rate.labels(model=self.model_name).set(hit_rate)


RECOMMENDED_GRAFANA_PANELS = [
    {
        "title": "Request Rate",
        "query": 'rate(llm_request_total[5m])',
        "unit": "req/s",
    },
    {
        "title": "p50/p95/p99 Latency",
        "query": 'histogram_quantile(0.95, rate(llm_request_duration_seconds_bucket[5m]))',
        "unit": "seconds",
    },
    {
        "title": "Error Rate",
        "query": 'llm_error_rate',
        "unit": "%",
    },
    {
        "title": "Tokens per Second",
        "query": 'llm_tokens_per_second',
        "unit": "tokens/s",
    },
    {
        "title": "Quality Score Distribution",
        "query": 'llm_quality_score_bucket',
        "unit": "score",
    },
    {
        "title": "Safety Violations",
        "query": 'rate(llm_safety_violations_total[1h])',
        "unit": "violations/h",
    },
]

if __name__ == "__main__":
    print("LLM Prometheus Monitoring")
    print("=" * 50)
    print(f"\nMetrics exported ({len(RECOMMENDED_GRAFANA_PANELS)} panels):")
    for panel in RECOMMENDED_GRAFANA_PANELS:
        print(f"  [{panel['title']}]: {panel['query'][:50]}")
    print("\nSLO Targets:")
    print("  p50 latency  < 1s")
    print("  p95 latency  < 5s")
    print("  p99 latency  < 10s")
    print("  Error rate   < 1%")
    print("  Availability > 99.9%")
    print("\nAlerts (Prometheus AlertManager):")
    print("  High latency:  p95 > 5s for 5min → page oncall")
    print("  Safety spike:  >10 violations/hour → immediate alert")
    print("  Error rate:    >5% for 2min → page oncall")
