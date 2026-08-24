"""llmgateway: Multi-provider LLM gateway with cost/latency/quality-aware routing,

automatic fallback, circuit breakers, adaptive EWMA performance tracking,
async batch processing, and a zero-dependency metrics dashboard.
"""

from llmgateway.circuit_breaker import CircuitBreaker, CircuitState
from llmgateway.dashboard import generate_dashboard_html, write_dashboard
from llmgateway.gateway import (
    AllModelsFailedError,
    AsyncLLMGateway,
    CircuitBreakerOpenError,
    GatewayAttempt,
    GatewayError,
    GatewayResponse,
    LLMGateway,
    NoEligibleModelError,
)
from llmgateway.metrics import (
    MetricsStore,
    ModelStats,
    RequestRecord,
    aggregate_by_model,
    aggregate_by_strategy,
)
from llmgateway.providers import (
    MODEL_REGISTRY,
    AsyncModelClient,
    ClientResponse,
    HttpModelClient,
    MockModelClient,
    ModelClient,
    ModelSpec,
)
from llmgateway.strategies import (
    AdaptiveRoutingStrategy,
    CostOptimizedStrategy,
    FallbackCascadeStrategy,
    LatencyOptimizedStrategy,
    QualityOptimizedStrategy,
    RoutingStrategy,
    WeightedScoreStrategy,
)

__version__ = "0.2.0"

__all__ = [
    # Core Gateway
    "LLMGateway",
    "AsyncLLMGateway",
    "GatewayResponse",
    "GatewayAttempt",
    "GatewayError",
    "NoEligibleModelError",
    "AllModelsFailedError",
    "CircuitBreakerOpenError",
    # Circuit Breaker
    "CircuitBreaker",
    "CircuitState",
    # Providers & Models
    "MODEL_REGISTRY",
    "ModelSpec",
    "ClientResponse",
    "ModelClient",
    "AsyncModelClient",
    "MockModelClient",
    "HttpModelClient",
    # Routing Strategies
    "RoutingStrategy",
    "CostOptimizedStrategy",
    "LatencyOptimizedStrategy",
    "QualityOptimizedStrategy",
    "WeightedScoreStrategy",
    "AdaptiveRoutingStrategy",
    "FallbackCascadeStrategy",
    # Observability & Metrics
    "RequestRecord",
    "MetricsStore",
    "ModelStats",
    "aggregate_by_model",
    "aggregate_by_strategy",
    "generate_dashboard_html",
    "write_dashboard",
]
