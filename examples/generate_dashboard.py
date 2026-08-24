"""Route a batch of synthetic requests and render the metrics dashboard.

Run with: python examples/generate_dashboard.py
Then open /tmp/llmgateway_example_dashboard.html in a browser.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from llmgateway.dashboard import write_dashboard
from llmgateway.gateway import LLMGateway
from llmgateway.metrics import MetricsStore
from llmgateway.providers import MODEL_REGISTRY, MockModelClient
from llmgateway.strategies import WeightedScoreStrategy

PROMPTS = [
    "Summarize this quarterly earnings report in three bullet points.",
    "Write a short apology email to a customer whose order was delayed.",
    "Explain the difference between TCP and UDP to a new engineer.",
    "Classify this support ticket as billing, technical, or general.",
    "Draft a one-paragraph product description for a wireless keyboard.",
]


def main() -> Path:
    models = list(MODEL_REGISTRY.values())
    clients = {m.name: MockModelClient(m, seed=i, failure_rate=0.05) for i, m in enumerate(models)}
    metrics_path = Path("/tmp/llmgateway_example_metrics.jsonl")
    metrics_path.unlink(missing_ok=True)
    store = MetricsStore(metrics_path)

    strategy = WeightedScoreStrategy(cost_weight=1.0, latency_weight=1.0, quality_weight=1.5)
    gateway = LLMGateway(models, clients, strategy, metrics_store=store, max_attempts=len(models))

    for i in range(40):
        gateway.route(PROMPTS[i % len(PROMPTS)])

    dashboard_path = write_dashboard(store.load(), "/tmp/llmgateway_example_dashboard.html")
    print(f"Dashboard written to {dashboard_path}")
    return dashboard_path


if __name__ == "__main__":
    main()
