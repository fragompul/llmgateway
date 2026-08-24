"""Routing strategies: algorithms that select the optimal model candidate.

Each strategy is a swappable policy. `LLMGateway` depends only on the
`RoutingStrategy` interface, allowing new policies (e.g. adaptive feedback,
contextual bandits, or SLA-driven tiers) to be added without modifying gateway core logic.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from llmgateway.providers import ModelSpec


class RoutingStrategy(ABC):
    """Abstract base class for all gateway routing policies."""

    @abstractmethod
    def select(self, candidates: list[ModelSpec]) -> ModelSpec:
        """Selects the best candidate model according to strategy criteria."""
        raise NotImplementedError

    def feedback(  # noqa: B027
        self,
        model_name: str,
        latency_ms: float,
        success: bool,
        cost_usd: float = 0.0,
    ) -> None:
        """Optional hook called after model execution to update runtime state."""
        pass


def _require_candidates(candidates: list[ModelSpec]) -> None:
    if not candidates:
        raise ValueError("No candidate models available to route to")


def _normalize(value: float, lo: float, hi: float) -> float:
    if hi == lo:
        return 0.0
    return (value - lo) / (hi - lo)


class CostOptimizedStrategy(RoutingStrategy):
    """Minimizes estimated monetary cost for a representative request size."""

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
    """Minimizes expected latency (using each model's static baseline latency)."""

    def select(self, candidates: list[ModelSpec]) -> ModelSpec:
        _require_candidates(candidates)
        return min(candidates, key=lambda m: m.baseline_latency_ms)


class QualityOptimizedStrategy(RoutingStrategy):
    """Maximizes the model's quality score, ignoring cost and latency."""

    def select(self, candidates: list[ModelSpec]) -> ModelSpec:
        _require_candidates(candidates)
        return max(candidates, key=lambda m: m.quality_score)


class WeightedScoreStrategy(RoutingStrategy):
    """Combines normalized cost, latency, and quality into a tunable composite score.

    Cost and latency are normalized to [0, 1] within the candidate set (min-max)
    and inverted (lower is better -> higher score); quality is already [0, 1]
    (higher is better). The final score is a weighted sum.
    """

    def __init__(
        self,
        cost_weight: float = 1.0,
        latency_weight: float = 1.0,
        quality_weight: float = 1.0,
        assumed_tokens_in: int = 500,
        assumed_tokens_out: int = 500,
    ) -> None:
        if cost_weight < 0 or latency_weight < 0 or quality_weight < 0:
            raise ValueError("weights must be non-negative")
        total = cost_weight + latency_weight + quality_weight
        if total == 0:
            raise ValueError("at least one weight must be positive")
        self.cost_weight = cost_weight
        self.latency_weight = latency_weight
        self.quality_weight = quality_weight
        self.assumed_tokens_in = assumed_tokens_in
        self.assumed_tokens_out = assumed_tokens_out

    def select(self, candidates: list[ModelSpec]) -> ModelSpec:
        _require_candidates(candidates)
        if len(candidates) == 1:
            return candidates[0]

        costs = [m.cost(self.assumed_tokens_in, self.assumed_tokens_out) for m in candidates]
        latencies = [m.baseline_latency_ms for m in candidates]
        min_cost, max_cost = min(costs), max(costs)
        min_latency, max_latency = min(latencies), max(latencies)

        best_model = candidates[0]
        best_score = float("-inf")
        for model, cost in zip(candidates, costs, strict=True):
            cost_score = 1.0 - _normalize(cost, min_cost, max_cost)
            latency_score = 1.0 - _normalize(model.baseline_latency_ms, min_latency, max_latency)
            score = (
                self.cost_weight * cost_score
                + self.latency_weight * latency_score
                + self.quality_weight * model.quality_score
            )
            if score > best_score:
                best_score = score
                best_model = model
        return best_model


class AdaptiveRoutingStrategy(RoutingStrategy):
    """Dynamically routes traffic using Exponentially Weighted Moving Average (EWMA) metrics.

    Unlike static strategies that only consider catalog baselines, this strategy
    continuously tracks observed live latencies and failure penalties, automatically
    shifting traffic away from degraded models in real time.
    """

    def __init__(
        self,
        alpha: float = 0.3,
        cost_weight: float = 1.0,
        latency_weight: float = 2.0,
        quality_weight: float = 1.0,
        error_penalty_ms: float = 3000.0,
    ) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in the range (0.0, 1.0]")
        if cost_weight < 0 or latency_weight < 0 or quality_weight < 0:
            raise ValueError("weights must be non-negative")

        self.alpha = alpha
        self.cost_weight = cost_weight
        self.latency_weight = latency_weight
        self.quality_weight = quality_weight
        self.error_penalty_ms = error_penalty_ms

        self._ewma_latency: dict[str, float] = {}
        self._sample_counts: dict[str, int] = {}

    def get_observed_latency(self, model: ModelSpec) -> float:
        """Returns the current EWMA latency for a model, falling back to its baseline."""
        return self._ewma_latency.get(model.name, model.baseline_latency_ms)

    def feedback(
        self,
        model_name: str,
        latency_ms: float,
        success: bool,
        cost_usd: float = 0.0,
    ) -> None:
        """Updates internal EWMA latency tracking based on actual execution results."""
        current_latency = self._ewma_latency.get(model_name, latency_ms)
        effective_latency = latency_ms if success else (latency_ms + self.error_penalty_ms)

        if model_name in self._ewma_latency:
            updated = self.alpha * effective_latency + (1.0 - self.alpha) * current_latency
        else:
            updated = effective_latency

        self._ewma_latency[model_name] = updated
        self._sample_counts[model_name] = self._sample_counts.get(model_name, 0) + 1

    def select(self, candidates: list[ModelSpec]) -> ModelSpec:
        _require_candidates(candidates)
        if len(candidates) == 1:
            return candidates[0]

        costs = [m.cost(500, 500) for m in candidates]
        latencies = [self.get_observed_latency(m) for m in candidates]
        min_cost, max_cost = min(costs), max(costs)
        min_latency, max_latency = min(latencies), max(latencies)

        best_model = candidates[0]
        best_score = float("-inf")
        for model, cost, latency in zip(candidates, costs, latencies, strict=True):
            cost_score = 1.0 - _normalize(cost, min_cost, max_cost)
            latency_score = 1.0 - _normalize(latency, min_latency, max_latency)
            score = (
                self.cost_weight * cost_score
                + self.latency_weight * latency_score
                + self.quality_weight * model.quality_score
            )
            if score > best_score:
                best_score = score
                best_model = model
        return best_model


class FallbackCascadeStrategy(RoutingStrategy):
    """Routes strictly down an ordered priority tier of model names."""

    def __init__(self, priority_order: list[str]) -> None:
        if not priority_order:
            raise ValueError("priority_order must contain at least one model name")
        self.priority_order = list(priority_order)

    def select(self, candidates: list[ModelSpec]) -> ModelSpec:
        _require_candidates(candidates)
        candidates_by_name = {m.name: m for m in candidates}
        for name in self.priority_order:
            if name in candidates_by_name:
                return candidates_by_name[name]
        # If none of the preferred models are candidates, pick highest quality remaining
        return max(candidates, key=lambda m: m.quality_score)
