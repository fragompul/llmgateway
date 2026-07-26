"""Routing strategies: given a set of candidate models, pick one.

Each strategy is a small, swappable policy -- `LLMGateway` depends only
on the `RoutingStrategy` interface, so adding a new policy (e.g. a
bandit that learns from observed latency/quality) doesn't touch the
gateway itself.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from llmgateway.providers import ModelSpec


class RoutingStrategy(ABC):
    @abstractmethod
    def select(self, candidates: list[ModelSpec]) -> ModelSpec:
        raise NotImplementedError


def _require_candidates(candidates: list[ModelSpec]) -> None:
    if not candidates:
        raise ValueError("No candidate models available to route to")


class CostOptimizedStrategy(RoutingStrategy):
    """Minimizes estimated cost for a representative request size."""

    def __init__(self, assumed_tokens_in: int = 500, assumed_tokens_out: int = 500) -> None:
        self.assumed_tokens_in = assumed_tokens_in
        self.assumed_tokens_out = assumed_tokens_out

    def select(self, candidates: list[ModelSpec]) -> ModelSpec:
        _require_candidates(candidates)
        return min(
            candidates,
            key=lambda m: m.cost(self.assumed_tokens_in, self.assumed_tokens_out),
        )


class LatencyOptimizedStrategy(RoutingStrategy):
    """Minimizes expected latency (using each model's baseline latency)."""

    def select(self, candidates: list[ModelSpec]) -> ModelSpec:
        _require_candidates(candidates)
        return min(candidates, key=lambda m: m.baseline_latency_ms)


class QualityOptimizedStrategy(RoutingStrategy):
    """Maximizes the model's quality score, ignoring cost and latency."""

    def select(self, candidates: list[ModelSpec]) -> ModelSpec:
        _require_candidates(candidates)
        return max(candidates, key=lambda m: m.quality_score)


class WeightedScoreStrategy(RoutingStrategy):
    """Combines normalized cost, latency, and quality into one score.

    Cost and latency are normalized to [0, 1] *within the candidate set*
    (min-max) and inverted (lower is better -> higher score); quality is
    already on [0, 1] and higher is better. The final score is a weighted
    sum, so this strategy makes the cost/latency/quality tradeoff an
    explicit, tunable parameter rather than a hardcoded priority order.
    """

    def __init__(
        self, cost_weight: float = 1.0, latency_weight: float = 1.0, quality_weight: float = 1.0
    ) -> None:
        if cost_weight < 0 or latency_weight < 0 or quality_weight < 0:
            raise ValueError("weights must be non-negative")
        total = cost_weight + latency_weight + quality_weight
        if total == 0:
            raise ValueError("at least one weight must be positive")
        self.cost_weight = cost_weight
        self.latency_weight = latency_weight
        self.quality_weight = quality_weight

    def select(self, candidates: list[ModelSpec]) -> ModelSpec:
        _require_candidates(candidates)
        if len(candidates) == 1:
            return candidates[0]

        costs = [m.cost(500, 500) for m in candidates]
        latencies = [m.baseline_latency_ms for m in candidates]
        min_cost, max_cost = min(costs), max(costs)
        min_latency, max_latency = min(latencies), max(latencies)

        best_model = candidates[0]
        best_score = float("-inf")
        for model, cost in zip(candidates, costs, strict=True):
            cost_score = 1 - _normalize(cost, min_cost, max_cost)
            latency_score = 1 - _normalize(model.baseline_latency_ms, min_latency, max_latency)
            score = (
                self.cost_weight * cost_score
                + self.latency_weight * latency_score
                + self.quality_weight * model.quality_score
            )
            if score > best_score:
                best_score = score
                best_model = model
        return best_model


def _normalize(value: float, lo: float, hi: float) -> float:
    if hi == lo:
        return 0.0
    return (value - lo) / (hi - lo)
