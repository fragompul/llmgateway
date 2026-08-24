"""Route the same batch of prompts under every strategy, and compare
which model got picked and at what total cost -- makes the cost/latency/
quality tradeoff concrete instead of abstract.

Run with: python examples/compare_strategies.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from llmgateway.gateway import LLMGateway
from llmgateway.metrics import MetricsStore, aggregate_by_model
from llmgateway.providers import MODEL_REGISTRY, MockModelClient
from llmgateway.strategies import (
    CostOptimizedStrategy,
    LatencyOptimizedStrategy,
    QualityOptimizedStrategy,
    WeightedScoreStrategy,
)

PROMPTS = [
    "Summarize this quarterly earnings report in three bullet points.",
    "Write a short apology email to a customer whose order was delayed.",
    "Explain the difference between TCP and UDP to a new engineer.",
]

STRATEGIES = {
    "cost": CostOptimizedStrategy(),
    "latency": LatencyOptimizedStrategy(),
    "quality": QualityOptimizedStrategy(),
    "weighted": WeightedScoreStrategy(cost_weight=1.0, latency_weight=1.0, quality_weight=1.5),
}


def main() -> dict:
    models = list(MODEL_REGISTRY.values())
    results = {}

    for strategy_name, strategy in STRATEGIES.items():
        clients = {
            m.name: MockModelClient(m, seed=i, failure_rate=0.0) for i, m in enumerate(models)
        }
        store = MetricsStore(f"/tmp/llmgateway_example_{strategy_name}.jsonl")
        store.path.unlink(missing_ok=True)
        gateway = LLMGateway(models, clients, strategy, metrics_store=store)

        for prompt in PROMPTS:
            gateway.route(prompt)

        stats = aggregate_by_model(store.load())
        chosen_models = sorted({s.model for s in stats})
        total_cost = sum(s.total_cost_usd for s in stats)
        results[strategy_name] = {"models_used": chosen_models, "total_cost": total_cost}
        print(f"{strategy_name:<10} -> models used: {chosen_models}, total cost: ${total_cost:.6f}")

    return results


if __name__ == "__main__":
    main()
