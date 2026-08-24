import pytest

from llmgateway.providers import ModelSpec
from llmgateway.strategies import (
    AdaptiveRoutingStrategy,
    CostOptimizedStrategy,
    FallbackCascadeStrategy,
    LatencyOptimizedStrategy,
    QualityOptimizedStrategy,
    WeightedScoreStrategy,
)

CHEAP = ModelSpec(
    "cheap",
    "p",
    cost_per_1m_input=0.5,
    cost_per_1m_output=1.0,
    baseline_latency_ms=2000,
    quality_score=0.6,
)
FAST = ModelSpec(
    "fast",
    "p",
    cost_per_1m_input=3.0,
    cost_per_1m_output=6.0,
    baseline_latency_ms=300,
    quality_score=0.8,
)
BEST = ModelSpec(
    "best",
    "p",
    cost_per_1m_input=10.0,
    cost_per_1m_output=20.0,
    baseline_latency_ms=2500,
    quality_score=0.99,
)
CANDIDATES = [CHEAP, FAST, BEST]


def test_cost_optimized_picks_cheapest():
    assert CostOptimizedStrategy().select(CANDIDATES).name == "cheap"


def test_latency_optimized_picks_fastest():
    assert LatencyOptimizedStrategy().select(CANDIDATES).name == "fast"


def test_quality_optimized_picks_highest_quality():
    assert QualityOptimizedStrategy().select(CANDIDATES).name == "best"


def test_weighted_score_cost_heavy_favors_cheap():
    strategy = WeightedScoreStrategy(cost_weight=10.0, latency_weight=0.1, quality_weight=0.1)
    assert strategy.select(CANDIDATES).name == "cheap"


def test_weighted_score_quality_heavy_favors_best():
    strategy = WeightedScoreStrategy(cost_weight=0.1, latency_weight=0.1, quality_weight=10.0)
    assert strategy.select(CANDIDATES).name == "best"


def test_weighted_score_single_candidate_short_circuits():
    strategy = WeightedScoreStrategy()
    assert strategy.select([FAST]).name == "fast"


def test_weighted_score_rejects_all_zero_weights():
    with pytest.raises(ValueError):
        WeightedScoreStrategy(cost_weight=0, latency_weight=0, quality_weight=0)


def test_weighted_score_rejects_negative_weights():
    with pytest.raises(ValueError):
        WeightedScoreStrategy(cost_weight=-1)


def test_fallback_cascade_selects_first_available():
    cascade = FallbackCascadeStrategy(priority_order=["non-existent", "fast", "cheap"])
    assert cascade.select(CANDIDATES).name == "fast"


def test_fallback_cascade_fallback_to_quality_when_no_match():
    cascade = FallbackCascadeStrategy(priority_order=["unrelated-1", "unrelated-2"])
    assert cascade.select(CANDIDATES).name == "best"


def test_fallback_cascade_invalid_params():
    with pytest.raises(ValueError):
        FallbackCascadeStrategy(priority_order=[])


def test_strategies_raise_on_empty_candidates():
    for strategy in [
        CostOptimizedStrategy(),
        LatencyOptimizedStrategy(),
        QualityOptimizedStrategy(),
        WeightedScoreStrategy(),
        AdaptiveRoutingStrategy(),
        FallbackCascadeStrategy(priority_order=["fast"]),
    ]:
        with pytest.raises(ValueError):
            strategy.select([])
