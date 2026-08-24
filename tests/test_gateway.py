import pytest

from llmgateway.circuit_breaker import CircuitBreaker, CircuitState
from llmgateway.gateway import (
    AllModelsFailedError,
    GatewayError,
    LLMGateway,
    NoEligibleModelError,
)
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
    assert response.tokens_in > 0
    assert response.tokens_out > 0
    assert len(response.attempt_history) == 1
    assert response.attempt_history[0].success is True


def test_route_falls_back_when_first_choice_fails():
    clients = {
        "cheap": MockModelClient(CHEAP, seed=1, failure_rate=1.0),  # always fails
        "premium": MockModelClient(PREMIUM, seed=1, failure_rate=0.0),
    }
    gateway = LLMGateway([CHEAP, PREMIUM], clients, CostOptimizedStrategy())

    response = gateway.route("hello world")

    assert response.model == "premium"
    assert response.attempts == 2
    assert len(response.attempt_history) == 2
    assert response.attempt_history[0].success is False
    assert response.attempt_history[1].success is True


def test_route_raises_when_all_candidates_fail():
    clients = {
        "cheap": MockModelClient(CHEAP, seed=1, failure_rate=1.0),
        "premium": MockModelClient(PREMIUM, seed=1, failure_rate=1.0),
    }
    gateway = LLMGateway([CHEAP, PREMIUM], clients, CostOptimizedStrategy())

    with pytest.raises(AllModelsFailedError):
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

    with pytest.raises(NoEligibleModelError):
        gateway.route("hello", min_quality=0.99)


def test_route_respects_max_cost_filter():
    clients = {
        "cheap": MockModelClient(CHEAP, seed=1, failure_rate=0.0),
        "premium": MockModelClient(PREMIUM, seed=1, failure_rate=0.0),
    }
    gateway = LLMGateway([CHEAP, PREMIUM], clients, CostOptimizedStrategy())

    # cheap cost for (500, 500) is 0.00075, premium is 0.0075
    response = gateway.route("hello", max_cost=0.001)
    assert response.model == "cheap"


def test_route_circuit_breaker_tripping_bypasses_failing_model():
    breakers = {
        "cheap": CircuitBreaker(name="cheap", failure_threshold=2, recovery_timeout=100.0),
        "premium": CircuitBreaker(name="premium", failure_threshold=2, recovery_timeout=100.0),
    }
    clients = {
        "cheap": MockModelClient(CHEAP, seed=1, failure_rate=1.0),
        "premium": MockModelClient(PREMIUM, seed=1, failure_rate=0.0),
    }
    gateway = LLMGateway(
        [CHEAP, PREMIUM],
        clients,
        CostOptimizedStrategy(),
        circuit_breakers=breakers,
        enable_circuit_breaker=True,
    )

    # First call: cheap fails (attempt 1), falls back to premium (attempt 2)
    resp1 = gateway.route("query 1")
    assert resp1.attempts == 2
    assert breakers["cheap"].consecutive_failures == 1

    # Second call: cheap fails again (attempt 1), falls back to premium (attempt 2), trips breaker!
    resp2 = gateway.route("query 2")
    assert resp2.attempts == 2
    assert breakers["cheap"].state == CircuitState.OPEN

    # Third call: cheap circuit is OPEN -> gateway immediately routes to premium with 1 attempt!
    resp3 = gateway.route("query 3")
    assert resp3.model == "premium"
    assert resp3.attempts == 1


def test_route_missing_client_raises_gateway_error():
    gateway = LLMGateway([CHEAP], {}, CostOptimizedStrategy())
    with pytest.raises(GatewayError):
        gateway.route("hello")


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
    assert records[0].error_message is not None
    assert records[1].model == "premium"
    assert records[1].success is True
