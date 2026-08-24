import asyncio

import pytest

from llmgateway.gateway import (
    AllModelsFailedError,
    AsyncLLMGateway,
    NoEligibleModelError,
)
from llmgateway.metrics import MetricsStore
from llmgateway.providers import MockModelClient, ModelSpec
from llmgateway.strategies import CostOptimizedStrategy

CHEAP = ModelSpec("cheap", "p", 0.5, 1.0, baseline_latency_ms=10.0, quality_score=0.6)
PREMIUM = ModelSpec("premium", "p", 5.0, 10.0, baseline_latency_ms=15.0, quality_score=0.95)


def test_async_gateway_route_success():
    clients = {
        "cheap": MockModelClient(CHEAP, seed=1, failure_rate=0.0, fixed_latency_ms=5.0),
        "premium": MockModelClient(PREMIUM, seed=1, failure_rate=0.0, fixed_latency_ms=5.0),
    }
    gateway = AsyncLLMGateway([CHEAP, PREMIUM], clients, CostOptimizedStrategy())

    async def run():
        return await gateway.route("test prompt")

    resp = asyncio.run(run())
    assert resp.model == "cheap"
    assert resp.success is True
    assert resp.attempts == 1
    assert resp.cost_usd > 0


def test_async_gateway_fallback():
    clients = {
        "cheap": MockModelClient(CHEAP, seed=1, failure_rate=1.0),
        "premium": MockModelClient(PREMIUM, seed=1, failure_rate=0.0),
    }
    gateway = AsyncLLMGateway([CHEAP, PREMIUM], clients, CostOptimizedStrategy())

    async def run():
        return await gateway.route("test prompt")

    resp = asyncio.run(run())
    assert resp.model == "premium"
    assert resp.attempts == 2
    assert len(resp.attempt_history) == 2
    assert resp.attempt_history[0].success is False
    assert resp.attempt_history[1].success is True


def test_async_gateway_all_failed():
    clients = {
        "cheap": MockModelClient(CHEAP, seed=1, failure_rate=1.0),
        "premium": MockModelClient(PREMIUM, seed=1, failure_rate=1.0),
    }
    gateway = AsyncLLMGateway([CHEAP, PREMIUM], clients, CostOptimizedStrategy())

    async def run():
        await gateway.route("test prompt")

    with pytest.raises(AllModelsFailedError):
        asyncio.run(run())


def test_async_gateway_filter_errors():
    clients = {"cheap": MockModelClient(CHEAP, seed=1)}
    gateway = AsyncLLMGateway([CHEAP], clients, CostOptimizedStrategy())

    async def run():
        await gateway.route("test prompt", min_quality=0.99)

    with pytest.raises(NoEligibleModelError):
        asyncio.run(run())


def test_async_gateway_route_batch():
    clients = {
        "cheap": MockModelClient(CHEAP, seed=1, failure_rate=0.0, fixed_latency_ms=5.0),
        "premium": MockModelClient(PREMIUM, seed=1, failure_rate=0.0, fixed_latency_ms=5.0),
    }
    gateway = AsyncLLMGateway([CHEAP, PREMIUM], clients, CostOptimizedStrategy())

    prompts = [f"Prompt number {i}" for i in range(10)]

    async def run():
        return await gateway.route_batch(prompts, concurrency_limit=4)

    responses = asyncio.run(run())
    assert len(responses) == 10
    for resp in responses:
        assert resp.success is True
        assert resp.model == "cheap"


def test_async_gateway_records_metrics(tmp_path):
    store = MetricsStore(tmp_path / "async_metrics.jsonl")
    clients = {
        "cheap": MockModelClient(CHEAP, seed=1, failure_rate=0.0),
        "premium": MockModelClient(PREMIUM, seed=1, failure_rate=0.0),
    }
    gateway = AsyncLLMGateway(
        [CHEAP, PREMIUM], clients, CostOptimizedStrategy(), metrics_store=store
    )

    async def run():
        await gateway.route("hello async")

    asyncio.run(run())
    records = store.load()
    assert len(records) == 1
    assert records[0].model == "cheap"
    assert records[0].success is True
