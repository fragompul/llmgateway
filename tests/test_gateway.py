import pytest

from llmgateway.gateway import GatewayError, LLMGateway
from llmgateway.metrics import MetricsStore
from llmgateway.providers import MockModelClient, ModelSpec
from llmgateway.strategies import CostOptimizedStrategy

CHEAP = ModelSpec("cheap", "p", 0.5, 1.0, baseline_latency_ms=100, quality_score=0.6)
PREMIUM = ModelSpec("premium", "p", 5.0, 10.0, baseline_latency_ms=100, quality_score=0.95)


def test_route_returns_selected_model_and_cost():
    clients = {
        "cheap": MockModelClient(CHEAP, seed=1, failure_rate=0.0),
        "premium": MockModelClient(PREMIUM, seed=1, failure_rate=0.0),
    }
    gateway = LLMGateway([CHEAP, PREMIUM], clients, CostOptimizedStrategy())

    response = gateway.route("hello world")

    assert response.model == "cheap"
    assert response.success is True
    assert response.cost_usd > 0
    assert response.attempts == 1


def test_route_falls_back_when_first_choice_fails():
    clients = {
        "cheap": MockModelClient(CHEAP, seed=1, failure_rate=1.0),  # always fails
        "premium": MockModelClient(PREMIUM, seed=1, failure_rate=0.0),
    }
    gateway = LLMGateway([CHEAP, PREMIUM], clients, CostOptimizedStrategy())

    response = gateway.route("hello world")

    assert response.model == "premium"
    assert response.attempts == 2


def test_route_raises_when_all_candidates_fail():
    clients = {
        "cheap": MockModelClient(CHEAP, seed=1, failure_rate=1.0),
        "premium": MockModelClient(PREMIUM, seed=1, failure_rate=1.0),
    }
    gateway = LLMGateway([CHEAP, PREMIUM], clients, CostOptimizedStrategy())

    with pytest.raises(GatewayError):
        gateway.route("hello world")


def test_route_respects_min_quality_filter():
    clients = {
        "cheap": MockModelClient(CHEAP, seed=1, failure_rate=0.0),
        "premium": MockModelClient(PREMIUM, seed=1, failure_rate=0.0),
    }
    gateway = LLMGateway([CHEAP, PREMIUM], clients, CostOptimizedStrategy())

    response = gateway.route("hello", min_quality=0.9)

    assert response.model == "premium"


def test_route_raises_when_min_quality_excludes_everything():
    clients = {"cheap": MockModelClient(CHEAP, seed=1)}
    gateway = LLMGateway([CHEAP], clients, CostOptimizedStrategy())

    with pytest.raises(GatewayError):
        gateway.route("hello", min_quality=0.99)


def test_route_records_metrics_for_success_and_failure(tmp_path):
    clients = {
        "cheap": MockModelClient(CHEAP, seed=1, failure_rate=1.0),
        "premium": MockModelClient(PREMIUM, seed=1, failure_rate=0.0),
    }
    store = MetricsStore(tmp_path / "metrics.jsonl")
    gateway = LLMGateway([CHEAP, PREMIUM], clients, CostOptimizedStrategy(), metrics_store=store)

    gateway.route("hello world")

    records = store.load()
    assert len(records) == 2
    assert records[0].model == "cheap"
    assert records[0].success is False
    assert records[0].cost_usd == 0.0
    assert records[1].model == "premium"
    assert records[1].success is True
