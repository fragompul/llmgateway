"""LLMGateway: routes a request to a model via a pluggable strategy, with
automatic fallback to the next-best model on failure, and records every
attempt to a MetricsStore.
"""

from __future__ import annotations

from dataclasses import dataclass

from llmgateway.metrics import MetricsStore, RequestRecord
from llmgateway.providers import MockModelClient, ModelSpec
from llmgateway.strategies import RoutingStrategy


class GatewayError(RuntimeError):
    """Raised when no model can satisfy a request (no candidates, or all
    candidates failed within the attempt budget)."""


@dataclass
class GatewayResponse:
    model: str
    output: str
    cost_usd: float
    latency_ms: float
    attempts: int
    success: bool


class LLMGateway:
    def __init__(
        self,
        models: list[ModelSpec],
        clients: dict[str, MockModelClient],
        strategy: RoutingStrategy,
        metrics_store: MetricsStore | None = None,
        max_attempts: int = 3,
    ) -> None:
        self.models = models
        self.clients = clients
        self.strategy = strategy
        self.metrics_store = metrics_store
        self.max_attempts = max_attempts

    def route(self, prompt: str, min_quality: float | None = None) -> GatewayResponse:
        candidates = [
            m for m in self.models if min_quality is None or m.quality_score >= min_quality
        ]
        if not candidates:
            raise GatewayError(f"No models satisfy min_quality={min_quality}")

        remaining = list(candidates)
        attempts = 0
        last_model_name: str | None = None

        while remaining and attempts < self.max_attempts:
            model = self.strategy.select(remaining)
            attempts += 1
            last_model_name = model.name

            response = self.clients[model.name].call(prompt)

            if response.success:
                cost = model.cost(response.tokens_in, response.tokens_out)
                self._record(model, cost, response.latency_ms, success=True, attempts=attempts)
                return GatewayResponse(
                    model=model.name,
                    output=response.output,
                    cost_usd=cost,
                    latency_ms=response.latency_ms,
                    attempts=attempts,
                    success=True,
                )

            # Failed calls aren't billed (no completion was returned).
            self._record(model, 0.0, response.latency_ms, success=False, attempts=attempts)
            remaining = [m for m in remaining if m.name != model.name]

        raise GatewayError(
            f"All {attempts} attempt(s) failed"
            + (f"; last model tried: {last_model_name}" if last_model_name else "")
        )

    def _record(
        self, model: ModelSpec, cost: float, latency_ms: float, success: bool, attempts: int
    ) -> None:
        if self.metrics_store is None:
            return
        self.metrics_store.record(
            RequestRecord(
                model=model.name,
                provider=model.provider,
                strategy=type(self.strategy).__name__,
                cost_usd=cost,
                latency_ms=latency_ms,
                success=success,
                attempts=attempts,
            )
        )
