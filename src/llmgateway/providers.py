"""Model registry and a deterministic simulated client.

Pricing is a point-in-time snapshot (see ``PRICING_AS_OF``); real
deployments should refresh it from each provider's current pricing page.
The Anthropic figures are accurate as of that date; the OpenAI figures
are illustrative, included only to demonstrate cross-provider routing.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

PRICING_AS_OF = "2026-06-24"


@dataclass(frozen=True)
class ModelSpec:
    name: str
    provider: str
    cost_per_1m_input: float
    cost_per_1m_output: float
    baseline_latency_ms: float
    quality_score: float  # 0-1, a rough proxy for benchmark/eval quality

    def cost(self, tokens_in: int, tokens_out: int) -> float:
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
    ),
    "claude-sonnet-5": ModelSpec(
        name="claude-sonnet-5",
        provider="anthropic",
        cost_per_1m_input=3.00,
        cost_per_1m_output=15.00,
        baseline_latency_ms=1400,
        quality_score=0.93,
    ),
    "claude-haiku-4-5": ModelSpec(
        name="claude-haiku-4-5",
        provider="anthropic",
        cost_per_1m_input=1.00,
        cost_per_1m_output=5.00,
        baseline_latency_ms=650,
        quality_score=0.83,
    ),
    "gpt-4o": ModelSpec(
        name="gpt-4o",
        provider="openai",
        cost_per_1m_input=2.50,
        cost_per_1m_output=10.00,
        baseline_latency_ms=1600,
        quality_score=0.90,
    ),
    "gpt-4o-mini": ModelSpec(
        name="gpt-4o-mini",
        provider="openai",
        cost_per_1m_input=0.15,
        cost_per_1m_output=0.60,
        baseline_latency_ms=700,
        quality_score=0.78,
    ),
}


@dataclass
class ClientResponse:
    output: str
    tokens_in: int
    tokens_out: int
    latency_ms: float
    success: bool


class MockModelClient:
    """A deterministic, offline stand-in for a real provider SDK call.

    Simulates latency (jittered around the model's baseline) and an
    occasional transient failure, so routing/fallback logic can be
    exercised in tests and examples without a network call or API key.
    """

    def __init__(self, model: ModelSpec, seed: int = 0, failure_rate: float = 0.0) -> None:
        self.model = model
        self.failure_rate = failure_rate
        self._rng = random.Random(seed)

    def call(self, prompt: str) -> ClientResponse:
        tokens_in = max(1, len(prompt.split()))
        tokens_out = max(1, int(tokens_in * self._rng.uniform(0.5, 1.5)))
        baseline = self.model.baseline_latency_ms
        latency_ms = max(50.0, self._rng.gauss(baseline, baseline * 0.15))
        success = self._rng.random() >= self.failure_rate
        output = f"[{self.model.name}] response to: {prompt[:40]}" if success else ""
        return ClientResponse(
            output=output,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=latency_ms,
            success=success,
        )
