"""Command-line interface: run a synthetic demo across all models and
strategies, then render a metrics dashboard.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from llmgateway.dashboard import write_dashboard
from llmgateway.gateway import GatewayError, LLMGateway
from llmgateway.metrics import MetricsStore, aggregate_by_model
from llmgateway.providers import MODEL_REGISTRY, MockModelClient
from llmgateway.strategies import (
    CostOptimizedStrategy,
    LatencyOptimizedStrategy,
    QualityOptimizedStrategy,
    WeightedScoreStrategy,
)

_STRATEGIES = {
    "cost": CostOptimizedStrategy(),
    "latency": LatencyOptimizedStrategy(),
    "quality": QualityOptimizedStrategy(),
    "weighted": WeightedScoreStrategy(cost_weight=1.0, latency_weight=1.0, quality_weight=1.5),
}

_PROMPTS = [
    "Summarize this quarterly earnings report in three bullet points.",
    "Write a short apology email to a customer whose order was delayed.",
    "Explain the difference between TCP and UDP to a new engineer.",
    "Classify this support ticket as billing, technical, or general.",
    "Draft a one-paragraph product description for a wireless keyboard.",
]


def cmd_demo(args: argparse.Namespace) -> None:
    models = list(MODEL_REGISTRY.values())
    clients = {
        m.name: MockModelClient(m, seed=i, failure_rate=args.failure_rate)
        for i, m in enumerate(models)
    }
    metrics_store = MetricsStore(args.metrics)
    strategy = _STRATEGIES[args.strategy]
    gateway = LLMGateway(models, clients, strategy, metrics_store=metrics_store)

    successes, failures = 0, 0
    for i in range(args.requests):
        prompt = _PROMPTS[i % len(_PROMPTS)]
        try:
            response = gateway.route(prompt)
            successes += 1
            print(
                f"[{i + 1}/{args.requests}] routed -> {response.model} "
                f"(${response.cost_usd:.5f})"
            )
        except GatewayError as exc:
            failures += 1
            print(f"[{i + 1}/{args.requests}] FAILED: {exc}")

    print(f"\n{successes} succeeded, {failures} failed.")

    records = metrics_store.load()
    for stats in aggregate_by_model(records):
        print(
            f"  {stats.model:<20} requests={stats.requests:<4} "
            f"success_rate={stats.success_rate:.0%} total_cost=${stats.total_cost_usd:.5f} "
            f"avg_latency={stats.avg_latency_ms:.0f}ms"
        )

    dashboard_path = write_dashboard(records, args.dashboard)
    print(f"\nDashboard written to {dashboard_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="llmgateway")
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", help="Route synthetic requests and render a dashboard")
    demo_p.add_argument("--requests", type=int, default=50)
    demo_p.add_argument("--strategy", choices=list(_STRATEGIES), default="weighted")
    demo_p.add_argument("--failure-rate", type=float, default=0.05)
    demo_p.add_argument("--metrics", default="gateway_metrics.jsonl")
    demo_p.add_argument("--dashboard", default="dashboard.html")
    demo_p.set_defaults(func=cmd_demo)

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
