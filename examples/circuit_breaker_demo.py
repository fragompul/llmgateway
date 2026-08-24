"""Circuit Breaker & Outage Resilience Demo.

Demonstrates how the Circuit Breaker trips after consecutive provider outages,
fast-failing failing endpoints to protect user latency and avoid hammering
degraded APIs.

Run with: python examples/circuit_breaker_demo.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from llmgateway.circuit_breaker import CircuitBreaker
from llmgateway.gateway import LLMGateway
from llmgateway.providers import MODEL_REGISTRY, MockModelClient
from llmgateway.strategies import CostOptimizedStrategy


def main() -> list[tuple[str, int]]:
    models = list(MODEL_REGISTRY.values())

    # Simulate 100% outage on the cheapest model (gpt-4o-mini)
    clients = {
        m.name: MockModelClient(m, seed=i, failure_rate=1.0 if m.name == "gpt-4o-mini" else 0.0)
        for i, m in enumerate(models)
    }

    breakers = {
        m.name: CircuitBreaker(name=m.name, failure_threshold=2, recovery_timeout=30.0)
        for m in models
    }

    gateway = LLMGateway(
        models=models,
        clients=clients,
        strategy=CostOptimizedStrategy(),
        circuit_breakers=breakers,
        enable_circuit_breaker=True,
    )

    history: list[tuple[str, int]] = []

    print("Simulating requests during an active outage on 'gpt-4o-mini':\n")
    for i in range(5):
        resp = gateway.route("Explain circuit breakers in distributed systems.")
        history.append((resp.model, resp.attempts))
        breaker_state = breakers["gpt-4o-mini"].state.value
        print(
            f"Request {i + 1}: routed to {resp.model:<18} | "
            f"attempts={resp.attempts} | gpt-4o-mini circuit={breaker_state}"
        )

    print("\nOutcome: After 2 failed attempts, circuit tripped to OPEN.")
    print("Subsequent requests bypassed the failing provider without wasted latency!")
    return history


if __name__ == "__main__":
    main()
