import pytest

from llmgateway.providers import ModelSpec
from llmgateway.strategies import AdaptiveRoutingStrategy

MODEL_A = ModelSpec(
    name="model-a",
    provider="prov",
    cost_per_1m_input=1.0,
    cost_per_1m_output=2.0,
    baseline_latency_ms=200.0,
    quality_score=0.90,
)
MODEL_B = ModelSpec(
    name="model-b",
    provider="prov",
    cost_per_1m_input=1.0,
    cost_per_1m_output=2.0,
    baseline_latency_ms=250.0,
    quality_score=0.90,
)


def test_adaptive_strategy_initially_favors_lower_baseline():
    strategy = AdaptiveRoutingStrategy(alpha=0.5, latency_weight=5.0)
    # Initially model-a has 200ms vs model-b 250ms
    assert strategy.select([MODEL_A, MODEL_B]).name == "model-a"


def test_adaptive_strategy_adapts_to_observed_latency():
    strategy = AdaptiveRoutingStrategy(alpha=0.5, latency_weight=5.0)

    # Simulate model-a suffering massive latency spike (1500ms)
    for _ in range(5):
        strategy.feedback("model-a", latency_ms=1500.0, success=True)

    # Simulate model-b remaining fast (200ms)
    for _ in range(5):
        strategy.feedback("model-b", latency_ms=200.0, success=True)

    # Strategy should now shift preference to model-b
    assert strategy.select([MODEL_A, MODEL_B]).name == "model-b"


def test_adaptive_strategy_applies_error_penalty():
    strategy = AdaptiveRoutingStrategy(alpha=0.8, latency_weight=5.0, error_penalty_ms=5000.0)

    # model-a encounters failures
    strategy.feedback("model-a", latency_ms=200.0, success=False)

    # EWMA latency for model-a should reflect penalty
    observed = strategy.get_observed_latency(MODEL_A)
    assert observed > 4000.0

    # Traffic shifts to model-b
    assert strategy.select([MODEL_A, MODEL_B]).name == "model-b"


def test_adaptive_strategy_recovers_after_improvements():
    strategy = AdaptiveRoutingStrategy(alpha=0.5, latency_weight=5.0)

    # Degradation
    strategy.feedback("model-a", latency_ms=3000.0, success=False)
    assert strategy.select([MODEL_A, MODEL_B]).name == "model-b"

    # Recovery: fast successful calls
    for _ in range(10):
        strategy.feedback("model-a", latency_ms=100.0, success=True)

    assert strategy.select([MODEL_A, MODEL_B]).name == "model-a"


def test_adaptive_strategy_single_candidate():
    strategy = AdaptiveRoutingStrategy()
    assert strategy.select([MODEL_A]).name == "model-a"


def test_adaptive_strategy_invalid_parameters():
    with pytest.raises(ValueError):
        AdaptiveRoutingStrategy(alpha=0.0)
    with pytest.raises(ValueError):
        AdaptiveRoutingStrategy(alpha=1.5)
    with pytest.raises(ValueError):
        AdaptiveRoutingStrategy(cost_weight=-1.0)
