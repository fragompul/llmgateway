"""Adaptive EWMA Routing Example.

Demonstrates how LLMGateway dynamically detects latency degradation
on a preferred model and shifts traffic to healthier alternatives in real time.

Run with: python examples/adaptive_routing.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from llmgateway.gateway import LLMGateway
from llmgateway.providers import MODEL_REGISTRY, MockModelClient
from llmgateway.strategies import AdaptiveRoutingStrategy


def main() -> list[str]:
    models = list(MODEL_REGISTRY.values())

    # Create clients with custom latency behavior:
    # Initially, claude-haiku-4-5 is fast (650ms baseline).
    clients = {m.name: MockModelClient(m, seed=i, failure_rate=0.0) for i, m in enumerate(models)}

    strategy = AdaptiveRoutingStrategy(alpha=0.5, latency_weight=3.0, cost_weight=1.0)
    gateway = LLMGateway(models, clients, strategy)

    prompt = "Summarize this ticket in one sentence."
    history: list[str] = []

    print("Phase 1: Healthy routing (Normal baselines)")
    for i in range(3):
        resp = gateway.route(prompt)
        history.append(resp.model)
        print(f"  Request {i + 1}: selected {resp.model} ({resp.latency_ms:.0f}ms)")

    print("\nPhase 2: Upstream provider degradation injected on 'gpt-4o-mini' & 'claude-haiku-4-5'")
    # Simulate high latency on the cheapest/fastest models
    clients["gpt-4o-mini"].fixed_latency_ms = 4500.0
    clients["claude-haiku-4-5"].fixed_latency_ms = 3500.0

    for i in range(5):
        resp = gateway.route(prompt)
        history.append(resp.model)
        print(f"  Request {i + 4}: dynamically routed -> {resp.model} ({resp.latency_ms:.0f}ms)")

    return history


if __name__ == "__main__":
    main()
