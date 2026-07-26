"""llmgateway: multi-provider LLM gateway with cost/latency/quality-aware
routing, automatic fallback, and a self-contained metrics dashboard."""

from llmgateway.dashboard import generate_dashboard_html, write_dashboard
from llmgateway.gateway import GatewayError, GatewayResponse, LLMGateway
from llmgateway.metrics import MetricsStore, ModelStats, RequestRecord, aggregate_by_model
from llmgateway.providers import MODEL_REGISTRY, ClientResponse, MockModelClient, ModelSpec
from llmgateway.strategies import (
    CostOptimizedStrategy,
    LatencyOptimizedStrategy,
    QualityOptimizedStrategy,
    RoutingStrategy,
    WeightedScoreStrategy,
)

__version__ = "0.1.0"

__all__ = [
    "MODEL_REGISTRY",
    "ModelSpec",
    "ClientResponse",
    "MockModelClient",
    "RoutingStrategy",
    "CostOptimizedStrategy",
    "LatencyOptimizedStrategy",
    "QualityOptimizedStrategy",
    "WeightedScoreStrategy",
    "LLMGateway",
    "GatewayResponse",
    "GatewayError",
    "RequestRecord",
    "MetricsStore",
    "ModelStats",
    "aggregate_by_model",
    "generate_dashboard_html",
    "write_dashboard",
]
