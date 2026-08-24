"""Asynchronous Concurrent Batch Routing Example.

Demonstrates how AsyncLLMGateway processes large batches of prompts
in parallel with non-blocking I/O and concurrency control.

Run with: python examples/async_routing.py
"""

import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from llmgateway.gateway import AsyncLLMGateway
from llmgateway.providers import MODEL_REGISTRY, MockModelClient
from llmgateway.strategies import WeightedScoreStrategy


async def async_main() -> int:
    models = list(MODEL_REGISTRY.values())
    clients = {
        m.name: MockModelClient(m, seed=i, failure_rate=0.0, fixed_latency_ms=40.0)
        for i, m in enumerate(models)
    }

    gateway = AsyncLLMGateway(
        models=models,
        clients=clients,
        strategy=WeightedScoreStrategy(cost_weight=1.0, latency_weight=1.0, quality_weight=1.0),
    )

    prompts = [
        f"Analyze financial statement #{i} and extract key EBITDA drivers." for i in range(25)
    ]

    print(f"Submitting {len(prompts)} prompts concurrently (concurrency limit = 8)...")
    start = time.perf_counter()

    responses = await gateway.route_batch(prompts, concurrency_limit=8)
    elapsed = (time.perf_counter() - start) * 1000.0

    print(f"\nCompleted {len(responses)} requests in {elapsed:.1f}ms")
    print(f"Sample response: model={responses[0].model}, cost=${responses[0].cost_usd:.6f}")

    return len(responses)


def main() -> int:
    return asyncio.run(async_main())


if __name__ == "__main__":
    main()
