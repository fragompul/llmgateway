"""Model registry, interfaces, HTTP client adapter, and simulated test client.

Pricing is a point-in-time snapshot (see ``PRICING_AS_OF``); production
deployments can initialize custom registries or refresh figures dynamically.
"""

from __future__ import annotations

import asyncio
import json
import random
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

PRICING_AS_OF = "2026-06-24"


@dataclass(frozen=True)
class ModelSpec:
    """Specification and pricing metadata for an LLM candidate."""

    name: str
    provider: str
    cost_per_1m_input: float
    cost_per_1m_output: float
    baseline_latency_ms: float
    quality_score: float  # 0.0 to 1.0 proxy for benchmark/eval quality
    context_window: int = 128_000
    supports_streaming: bool = True
    description: str = ""

    def cost(self, tokens_in: int, tokens_out: int) -> float:
        """Calculates estimated total cost in USD for the given token counts."""
        return (tokens_in / 1_000_000) * self.cost_per_1m_input + (
            tokens_out / 1_000_000
        ) * self.cost_per_1m_output


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "claude-opus-4-8": ModelSpec(
        name="claude-opus-4-8",
        provider="anthropic",
        cost_per_1m_input=5.00,
        cost_per_1m_output=25.00,
        baseline_latency_ms=2200,
        quality_score=0.97,
        context_window=200_000,
        description="Anthropic flagship model for complex multi-step reasoning",
    ),
    "claude-sonnet-5": ModelSpec(
        name="claude-sonnet-5",
        provider="anthropic",
        cost_per_1m_input=3.00,
        cost_per_1m_output=15.00,
        baseline_latency_ms=1400,
        quality_score=0.93,
        context_window=200_000,
        description="High-capability workhorse balancing speed, intelligence, and price",
    ),
    "claude-haiku-4-5": ModelSpec(
        name="claude-haiku-4-5",
        provider="anthropic",
        cost_per_1m_input=1.00,
        cost_per_1m_output=5.00,
        baseline_latency_ms=650,
        quality_score=0.83,
        context_window=200_000,
        description="Fast, low-latency Anthropic model for high-volume tasks",
    ),
    "gpt-4o": ModelSpec(
        name="gpt-4o",
        provider="openai",
        cost_per_1m_input=2.50,
        cost_per_1m_output=10.00,
        baseline_latency_ms=1600,
        quality_score=0.90,
        context_window=128_000,
        description="OpenAI multimodal flagship with high reasoning capability",
    ),
    "gpt-4o-mini": ModelSpec(
        name="gpt-4o-mini",
        provider="openai",
        cost_per_1m_input=0.15,
        cost_per_1m_output=0.60,
        baseline_latency_ms=700,
        quality_score=0.78,
        context_window=128_000,
        description="Ultra-low-cost OpenAI model for lightweight high-throughput routing",
    ),
}


@dataclass
class ClientResponse:
    """The raw response from an LLM model invocation."""

    output: str
    tokens_in: int
    tokens_out: int
    latency_ms: float
    success: bool
    error_message: str | None = None


@runtime_checkable
class ModelClient(Protocol):
    """Synchronous interface that all model client adapters must satisfy."""

    def call(self, prompt: str) -> ClientResponse:
        """Executes a prompt against the underlying model."""
        ...


@runtime_checkable
class AsyncModelClient(Protocol):
    """Asynchronous interface for non-blocking concurrent LLM execution."""

    async def call_async(self, prompt: str) -> ClientResponse:
        """Executes a prompt asynchronously against the underlying model."""
        ...


class MockModelClient:
    """A deterministic, offline stand-in for real provider SDK calls.

    Simulates latency (jittered around the model's baseline) and configurable
    transient failure rates, allowing routing, fallback, and circuit breaker
    logic to be thoroughly exercised without API keys or network requests.
    """

    def __init__(
        self,
        model: ModelSpec,
        seed: int = 0,
        failure_rate: float = 0.0,
        fixed_latency_ms: float | None = None,
    ) -> None:
        self.model = model
        self.failure_rate = failure_rate
        self.fixed_latency_ms = fixed_latency_ms
        self._rng = random.Random(seed)

    def call(self, prompt: str) -> ClientResponse:
        tokens_in = max(1, len(prompt.split()))
        tokens_out = max(1, int(tokens_in * self._rng.uniform(0.5, 1.5)))

        if self.fixed_latency_ms is not None:
            latency_ms = self.fixed_latency_ms
        else:
            baseline = self.model.baseline_latency_ms
            latency_ms = max(20.0, self._rng.gauss(baseline, baseline * 0.15))

        success = self._rng.random() >= self.failure_rate
        if success:
            output = f"[{self.model.name}] response to: {prompt[:40]}"
            error_message = None
        else:
            output = ""
            error_message = f"Simulated upstream error for {self.model.name}"

        return ClientResponse(
            output=output,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=latency_ms,
            success=success,
            error_message=error_message,
        )

    async def call_async(self, prompt: str) -> ClientResponse:
        """Async implementation simulating non-blocking network I/O."""
        # Calculate response characteristics synchronously
        resp = self.call(prompt)
        # Yield to event loop to simulate network latency if desired
        simulated_delay = min(0.05, resp.latency_ms / 1000.0)
        await asyncio.sleep(simulated_delay)
        return resp


class HttpModelClient:
    """Production-grade HTTP client adapter with zero external dependencies.

    Directly interacts with OpenAI-compatible or Anthropic-compatible REST APIs
    using Python's standard `urllib.request`.
    """

    def __init__(
        self,
        api_url: str,
        api_key: str,
        model_name: str,
        timeout_seconds: float = 30.0,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.api_url = api_url
        self.api_key = api_key
        self.model_name = model_name
        self.timeout_seconds = timeout_seconds
        self.extra_headers = extra_headers or {}

    def call(self, prompt: str) -> ClientResponse:
        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
        }
        data = json.dumps(payload).encode("utf-8")

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            **self.extra_headers,
        }

        req = urllib.request.Request(self.api_url, data=data, headers=headers, method="POST")
        start_time = time.perf_counter()

        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as response:
                latency_ms = (time.perf_counter() - start_time) * 1000.0
                body = json.loads(response.read().decode("utf-8"))

                # Extract completion from OpenAI-compatible schema
                choices = body.get("choices", [])
                content = choices[0]["message"]["content"] if choices else ""
                usage = body.get("usage", {})
                tokens_in = usage.get("prompt_tokens", len(prompt.split()))
                tokens_out = usage.get("completion_tokens", len(content.split()))

                return ClientResponse(
                    output=content,
                    tokens_in=tokens_in,
                    tokens_out=tokens_out,
                    latency_ms=latency_ms,
                    success=True,
                )
        except Exception as exc:
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            return ClientResponse(
                output="",
                tokens_in=len(prompt.split()),
                tokens_out=0,
                latency_ms=latency_ms,
                success=False,
                error_message=str(exc),
            )

    async def call_async(self, prompt: str) -> ClientResponse:
        """Executes the HTTP call in a background thread to avoid blocking the event loop."""
        return await asyncio.to_thread(self.call, prompt)
