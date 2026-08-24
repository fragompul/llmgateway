"""Route a request through the gateway with automatic fallback.

Run with: python examples/basic_routing.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from llmgateway.gateway import LLMGateway
from llmgateway.providers import MODEL_REGISTRY, MockModelClient
from llmgateway.strategies import CostOptimizedStrategy


def main() -> str:
    models = list(MODEL_REGISTRY.values())
    clients = {m.name: MockModelClient(m, seed=i, failure_rate=0.0) for i, m in enumerate(models)}

    gateway = LLMGateway(models, clients, CostOptimizedStrategy())
    response = gateway.route("Summarize this quarterly earnings report in three bullet points.")

    print(f"Routed to: {response.model}")
    print(f"Cost: ${response.cost_usd:.6f}")
    print(f"Latency: {response.latency_ms:.0f} ms")
    print(f"Attempts: {response.attempts}")

    return response.model


if __name__ == "__main__":
    main()
