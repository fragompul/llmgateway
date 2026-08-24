"""LLMGateway: production-grade sync and async routing engine with fallback,

circuit breakers, and telemetry collection.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from llmgateway.circuit_breaker import CircuitBreaker
from llmgateway.metrics import MetricsStore, RequestRecord
from llmgateway.providers import AsyncModelClient, ModelClient, ModelSpec
from llmgateway.strategies import RoutingStrategy


class GatewayError(RuntimeError):
    """Base exception for all LLMGateway routing errors."""


class NoEligibleModelError(GatewayError):
    """Raised when no candidate models satisfy the specified filter criteria."""


class AllModelsFailedError(GatewayError):
    """Raised when all candidate models failed within the maximum attempt budget."""


class CircuitBreakerOpenError(GatewayError):
    """Raised when a request cannot be satisfied because all candidate circuits are open."""


@dataclass
class GatewayAttempt:
    """Detailed metadata for a single model execution attempt during routing."""

    model: str
    provider: str
    latency_ms: float
    success: bool
    error_message: str | None = None


@dataclass
class GatewayResponse:
    """The final result of a successful gateway routing operation."""

    model: str
    output: str
    cost_usd: float
    latency_ms: float
    attempts: int
    success: bool
    tokens_in: int = 0
    tokens_out: int = 0
    request_id: str = ""
    attempt_history: list[GatewayAttempt] = field(default_factory=list)


class LLMGateway:
    """Synchronous multi-provider LLM gateway with intelligent fallback and circuit breaking."""

    def __init__(
        self,
        models: Sequence[ModelSpec],
        clients: Mapping[str, ModelClient],
        strategy: RoutingStrategy,
        metrics_store: MetricsStore | None = None,
        max_attempts: int = 3,
        circuit_breakers: dict[str, CircuitBreaker] | None = None,
        enable_circuit_breaker: bool = True,
    ) -> None:
        self.models = list(models)
        self.clients = clients
        self.strategy = strategy
        self.metrics_store = metrics_store
        self.max_attempts = max_attempts
        self.enable_circuit_breaker = enable_circuit_breaker

        if circuit_breakers is not None:
            self.circuit_breakers = circuit_breakers
        elif enable_circuit_breaker:
            self.circuit_breakers = {m.name: CircuitBreaker(name=m.name) for m in self.models}
        else:
            self.circuit_breakers = {}

    def _filter_candidates(
        self,
        min_quality: float | None = None,
        max_cost: float | None = None,
        assumed_tokens: tuple[int, int] = (500, 500),
    ) -> list[ModelSpec]:
        candidates: list[ModelSpec] = []
        for m in self.models:
            if min_quality is not None and m.quality_score < min_quality:
                continue
            if max_cost is not None and m.cost(*assumed_tokens) > max_cost:
                continue
            candidates.append(m)
        return candidates

    def route(
        self,
        prompt: str,
        min_quality: float | None = None,
        max_cost: float | None = None,
        request_id: str | None = None,
    ) -> GatewayResponse:
        """Routes a prompt to the optimal model with automatic fallback and telemetry."""
        req_id = request_id or uuid.uuid4().hex[:12]
        candidates = self._filter_candidates(min_quality=min_quality, max_cost=max_cost)
        if not candidates:
            raise NoEligibleModelError(
                f"No models satisfy constraints: min_quality={min_quality}, max_cost={max_cost}"
            )

        remaining = list(candidates)
        attempts = 0
        total_latency_ms = 0.0
        attempt_history: list[GatewayAttempt] = []
        last_model_name: str | None = None

        while remaining and attempts < self.max_attempts:
            # Filter by circuit breaker availability if enabled
            available_remaining = [
                m
                for m in remaining
                if not self.enable_circuit_breaker
                or self.circuit_breakers.get(m.name, CircuitBreaker(name=m.name)).is_available
            ]

            # If all candidates are tripped open, allow one trial probe to test recovery
            pool_to_select = available_remaining if available_remaining else remaining

            model = self.strategy.select(pool_to_select)
            attempts += 1
            last_model_name = model.name
            breaker = self.circuit_breakers.get(model.name)

            client = self.clients.get(model.name)
            if client is None:
                raise GatewayError(f"No client configured for model '{model.name}'")

            start_t = time.perf_counter()
            response = client.call(prompt)
            call_latency = (time.perf_counter() - start_t) * 1000.0
            # Use client's reported latency if available and greater than 0
            effective_latency = response.latency_ms if response.latency_ms > 0 else call_latency
            total_latency_ms += effective_latency

            attempt_history.append(
                GatewayAttempt(
                    model=model.name,
                    provider=model.provider,
                    latency_ms=effective_latency,
                    success=response.success,
                    error_message=response.error_message,
                )
            )

            # Inform strategy feedback loop
            self.strategy.feedback(
                model_name=model.name,
                latency_ms=effective_latency,
                success=response.success,
                cost_usd=model.cost(response.tokens_in, response.tokens_out)
                if response.success
                else 0.0,
            )

            if response.success:
                if breaker:
                    breaker.record_success()
                cost = model.cost(response.tokens_in, response.tokens_out)
                self._record(
                    model=model,
                    cost=cost,
                    latency_ms=effective_latency,
                    success=True,
                    attempts=attempts,
                    request_id=req_id,
                    tokens_in=response.tokens_in,
                    tokens_out=response.tokens_out,
                )
                return GatewayResponse(
                    model=model.name,
                    output=response.output,
                    cost_usd=cost,
                    latency_ms=total_latency_ms,
                    attempts=attempts,
                    success=True,
                    tokens_in=response.tokens_in,
                    tokens_out=response.tokens_out,
                    request_id=req_id,
                    attempt_history=attempt_history,
                )

            # Execution failed: record breaker failure and telemetry (cost is $0 for failures)
            if breaker:
                breaker.record_failure()
            self._record(
                model=model,
                cost=0.0,
                latency_ms=effective_latency,
                success=False,
                attempts=attempts,
                request_id=req_id,
                tokens_in=response.tokens_in,
                tokens_out=0,
                error_message=response.error_message,
            )
            remaining = [m for m in remaining if m.name != model.name]

        raise AllModelsFailedError(
            f"All {attempts} attempt(s) failed"
            + (f"; last model tried: {last_model_name}" if last_model_name else "")
        )

    def _record(
        self,
        model: ModelSpec,
        cost: float,
        latency_ms: float,
        success: bool,
        attempts: int,
        request_id: str,
        tokens_in: int = 0,
        tokens_out: int = 0,
        error_message: str | None = None,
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
                request_id=request_id,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                error_message=error_message,
            )
        )


class AsyncLLMGateway:
    """Asynchronous multi-provider LLM gateway for high-concurrency non-blocking routing."""

    def __init__(
        self,
        models: Sequence[ModelSpec],
        clients: Mapping[str, ModelClient | AsyncModelClient],
        strategy: RoutingStrategy,
        metrics_store: MetricsStore | None = None,
        max_attempts: int = 3,
        circuit_breakers: dict[str, CircuitBreaker] | None = None,
        enable_circuit_breaker: bool = True,
    ) -> None:
        self.models = list(models)
        self.clients = clients
        self.strategy = strategy
        self.metrics_store = metrics_store
        self.max_attempts = max_attempts
        self.enable_circuit_breaker = enable_circuit_breaker

        if circuit_breakers is not None:
            self.circuit_breakers = circuit_breakers
        elif enable_circuit_breaker:
            self.circuit_breakers = {m.name: CircuitBreaker(name=m.name) for m in self.models}
        else:
            self.circuit_breakers = {}

    def _filter_candidates(
        self,
        min_quality: float | None = None,
        max_cost: float | None = None,
        assumed_tokens: tuple[int, int] = (500, 500),
    ) -> list[ModelSpec]:
        candidates: list[ModelSpec] = []
        for m in self.models:
            if min_quality is not None and m.quality_score < min_quality:
                continue
            if max_cost is not None and m.cost(*assumed_tokens) > max_cost:
                continue
            candidates.append(m)
        return candidates

    async def route(
        self,
        prompt: str,
        min_quality: float | None = None,
        max_cost: float | None = None,
        request_id: str | None = None,
    ) -> GatewayResponse:
        """Asynchronously routes a prompt to the optimal model with non-blocking fallback."""
        req_id = request_id or uuid.uuid4().hex[:12]
        candidates = self._filter_candidates(min_quality=min_quality, max_cost=max_cost)
        if not candidates:
            raise NoEligibleModelError(
                f"No models satisfy constraints: min_quality={min_quality}, max_cost={max_cost}"
            )

        remaining = list(candidates)
        attempts = 0
        total_latency_ms = 0.0
        attempt_history: list[GatewayAttempt] = []
        last_model_name: str | None = None

        while remaining and attempts < self.max_attempts:
            available_remaining = [
                m
                for m in remaining
                if not self.enable_circuit_breaker
                or self.circuit_breakers.get(m.name, CircuitBreaker(name=m.name)).is_available
            ]
            pool_to_select = available_remaining if available_remaining else remaining

            model = self.strategy.select(pool_to_select)
            attempts += 1
            last_model_name = model.name
            breaker = self.circuit_breakers.get(model.name)

            client = self.clients.get(model.name)
            if client is None:
                raise GatewayError(f"No client configured for model '{model.name}'")

            start_t = time.perf_counter()
            if isinstance(client, AsyncModelClient):
                response = await client.call_async(prompt)
            else:
                response = await asyncio.to_thread(client.call, prompt)

            call_latency = (time.perf_counter() - start_t) * 1000.0
            effective_latency = response.latency_ms if response.latency_ms > 0 else call_latency
            total_latency_ms += effective_latency

            attempt_history.append(
                GatewayAttempt(
                    model=model.name,
                    provider=model.provider,
                    latency_ms=effective_latency,
                    success=response.success,
                    error_message=response.error_message,
                )
            )

            self.strategy.feedback(
                model_name=model.name,
                latency_ms=effective_latency,
                success=response.success,
                cost_usd=model.cost(response.tokens_in, response.tokens_out)
                if response.success
                else 0.0,
            )

            if response.success:
                if breaker:
                    breaker.record_success()
                cost = model.cost(response.tokens_in, response.tokens_out)
                self._record(
                    model=model,
                    cost=cost,
                    latency_ms=effective_latency,
                    success=True,
                    attempts=attempts,
                    request_id=req_id,
                    tokens_in=response.tokens_in,
                    tokens_out=response.tokens_out,
                )
                return GatewayResponse(
                    model=model.name,
                    output=response.output,
                    cost_usd=cost,
                    latency_ms=total_latency_ms,
                    attempts=attempts,
                    success=True,
                    tokens_in=response.tokens_in,
                    tokens_out=response.tokens_out,
                    request_id=req_id,
                    attempt_history=attempt_history,
                )

            if breaker:
                breaker.record_failure()
            self._record(
                model=model,
                cost=0.0,
                latency_ms=effective_latency,
                success=False,
                attempts=attempts,
                request_id=req_id,
                tokens_in=response.tokens_in,
                tokens_out=0,
                error_message=response.error_message,
            )
            remaining = [m for m in remaining if m.name != model.name]

        raise AllModelsFailedError(
            f"All {attempts} attempt(s) failed"
            + (f"; last model tried: {last_model_name}" if last_model_name else "")
        )

    async def route_batch(
        self,
        prompts: list[str],
        min_quality: float | None = None,
        max_cost: float | None = None,
        concurrency_limit: int = 10,
    ) -> list[GatewayResponse]:
        """Routes a batch of prompts concurrently subject to a concurrency semaphore."""
        sem = asyncio.Semaphore(concurrency_limit)

        async def _bounded_route(p: str) -> GatewayResponse:
            async with sem:
                return await self.route(p, min_quality=min_quality, max_cost=max_cost)

        tasks = [_bounded_route(p) for p in prompts]
        return await asyncio.gather(*tasks)

    def _record(
        self,
        model: ModelSpec,
        cost: float,
        latency_ms: float,
        success: bool,
        attempts: int,
        request_id: str,
        tokens_in: int = 0,
        tokens_out: int = 0,
        error_message: str | None = None,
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
                request_id=request_id,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                error_message=error_message,
            )
        )
