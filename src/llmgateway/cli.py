"""Command-line interface: execute demos, compare strategies, and inspect metrics."""

from __future__ import annotations

import argparse
import contextlib
from collections.abc import Sequence
from pathlib import Path

from llmgateway.circuit_breaker import CircuitBreaker
from llmgateway.dashboard import write_dashboard
from llmgateway.gateway import GatewayError, LLMGateway
from llmgateway.metrics import MetricsStore, aggregate_by_model, aggregate_by_strategy
from llmgateway.providers import MODEL_REGISTRY, MockModelClient
from llmgateway.strategies import (
    AdaptiveRoutingStrategy,
    CostOptimizedStrategy,
    FallbackCascadeStrategy,
    LatencyOptimizedStrategy,
    QualityOptimizedStrategy,
    RoutingStrategy,
    WeightedScoreStrategy,
)

_PROMPTS = [
    "Summarize this quarterly earnings report in three bullet points.",
    "Write a short apology email to a customer whose order was delayed.",
    "Explain the difference between TCP and UDP to a new engineer.",
    "Classify this support ticket as billing, technical, or general.",
    "Draft a one-paragraph product description for a wireless keyboard.",
    "Write a Python function to validate email addresses using regex.",
    "Translate the following executive summary into French and Spanish.",
    "Analyze the latency bottlenecks in a microservices architecture.",
]


def _get_strategy(name: str) -> RoutingStrategy:
    strategies: dict[str, RoutingStrategy] = {
        "cost": CostOptimizedStrategy(),
        "latency": LatencyOptimizedStrategy(),
        "quality": QualityOptimizedStrategy(),
        "weighted": WeightedScoreStrategy(
            cost_weight=1.0, latency_weight=1.0, quality_weight=1.5
        ),
        "adaptive": AdaptiveRoutingStrategy(alpha=0.4, latency_weight=2.0),
        "cascade": FallbackCascadeStrategy(
            priority_order=["claude-sonnet-5", "gpt-4o", "claude-haiku-4-5"]
        ),
    }
    if name not in strategies:
        raise ValueError(f"Unknown strategy: {name}")
    return strategies[name]


def cmd_demo(args: argparse.Namespace) -> None:
    """Runs a synthetic request routing demo with optional circuit breaking."""
    models = list(MODEL_REGISTRY.values())
    clients = {
        m.name: MockModelClient(m, seed=i, failure_rate=args.failure_rate)
        for i, m in enumerate(models)
    }
    metrics_store = MetricsStore(args.metrics)
    strategy = _get_strategy(args.strategy)
    breakers = (
        {m.name: CircuitBreaker(name=m.name, failure_threshold=2) for m in models}
        if args.circuit_breaker
        else None
    )

    gateway = LLMGateway(
        models=models,
        clients=clients,
        strategy=strategy,
        metrics_store=metrics_store,
        circuit_breakers=breakers,
        enable_circuit_breaker=args.circuit_breaker,
    )

    print(
        f"\nStarting Demo: {args.requests} requests | "
        f"strategy={args.strategy} | failure_rate={args.failure_rate:.0%}"
    )
    print("=" * 70)

    successes, failures = 0, 0
    for i in range(args.requests):
        prompt = _PROMPTS[i % len(_PROMPTS)]
        try:
            response = gateway.route(prompt)
            successes += 1
            print(
                f"[{i + 1:02d}/{args.requests:02d}] routed -> {response.model:<18} "
                f"attempts={response.attempts} "
                f"cost=${response.cost_usd:.5f} "
                f"latency={response.latency_ms:.0f}ms"
            )
        except GatewayError as exc:
            failures += 1
            print(f"[{i + 1:02d}/{args.requests:02d}] FAILED: {exc}")

    print("=" * 70)
    print(f"Results: {successes} succeeded, {failures} failed.\n")

    records = metrics_store.load()
    print(
        f"{'Model':<18} {'Requests':<9} {'Success':<9} "
        f"{'Spend ($)':<12} {'Avg (ms)':<10} {'P95 (ms)':<10}"
    )
    print("-" * 72)
    for stats in aggregate_by_model(records):
        print(
            f"{stats.model:<18} {stats.requests:<9} {stats.success_rate:<9.0%} "
            f"${stats.total_cost_usd:<11.5f} "
            f"{stats.avg_latency_ms:<10.0f} {stats.p95_latency_ms:<10.0f}"
        )

    dashboard_path = write_dashboard(records, args.dashboard)
    print(f"\nInteractive dashboard generated at: {dashboard_path}")


def cmd_benchmark(args: argparse.Namespace) -> None:
    """Executes a side-by-side benchmark comparing multiple routing strategies."""
    models = list(MODEL_REGISTRY.values())
    metrics_path = Path(args.metrics)
    metrics_path.unlink(missing_ok=True)
    metrics_store = MetricsStore(metrics_path)

    strategies_to_test = ["cost", "latency", "quality", "weighted", "adaptive"]

    print(
        f"\nExecuting Strategy Benchmark ({args.requests} reqs/strategy, "
        f"failure_rate={args.failure_rate:.0%})"
    )
    print("=" * 72)

    for strat_name in strategies_to_test:
        clients = {
            m.name: MockModelClient(m, seed=i + 42, failure_rate=args.failure_rate)
            for i, m in enumerate(models)
        }
        strategy = _get_strategy(strat_name)
        gateway = LLMGateway(
            models=models,
            clients=clients,
            strategy=strategy,
            metrics_store=metrics_store,
            enable_circuit_breaker=True,
        )

        for i in range(args.requests):
            prompt = _PROMPTS[i % len(_PROMPTS)]
            with contextlib.suppress(GatewayError):
                gateway.route(prompt)

    records = metrics_store.load()
    strat_summary = aggregate_by_strategy(records)

    print(
        f"{'Strategy':<26} {'Requests':<9} {'Success':<9} "
        f"{'Total Spend':<13} {'Avg (ms)':<10} {'P95 (ms)':<10}"
    )
    print("-" * 78)
    for strat, data in strat_summary.items():
        print(
            f"{strat:<26} {data['requests']:<9} {data['success_rate']:<9.0%} "
            f"${data['total_cost_usd']:<12.5f} "
            f"{data['avg_latency_ms']:<10.0f} {data['p95_latency_ms']:<10.0f}"
        )

    if args.dashboard:
        dash_path = write_dashboard(records, args.dashboard)
        print(f"\nBenchmark dashboard saved to: {dash_path}")


def cmd_inspect(args: argparse.Namespace) -> None:
    """Inspects and summarizes a previously recorded metrics JSONL log."""
    store = MetricsStore(args.metrics)
    records = store.load()
    if not records:
        print(f"No records found in {args.metrics}")
        return

    print(f"\nMetrics Telemetry Inspection: {args.metrics} ({len(records)} total records)")
    print("=" * 74)
    for stats in aggregate_by_model(records):
        print(
            f"{stats.model:<18} requests={stats.requests:<4} success={stats.success_rate:.0%} "
            f"cost=${stats.total_cost_usd:.5f} avg={stats.avg_latency_ms:.0f}ms "
            f"p95={stats.p95_latency_ms:.0f}ms"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llmgateway",
        description="Production-grade multi-provider LLM routing, fallback & observability gateway",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # Demo subcommand
    demo_p = sub.add_parser("demo", help="Route synthetic requests and render a dashboard")
    demo_p.add_argument("--requests", type=int, default=50, help="Number of requests to route")
    demo_p.add_argument(
        "--strategy",
        choices=["cost", "latency", "quality", "weighted", "adaptive", "cascade"],
        default="weighted",
        help="Routing algorithm",
    )
    demo_p.add_argument(
        "--failure-rate", type=float, default=0.05, help="Simulated transient failure rate"
    )
    demo_p.add_argument(
        "--circuit-breaker",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable circuit breaker protection",
    )
    demo_p.add_argument("--metrics", default="gateway_metrics.jsonl", help="Metrics output file")
    demo_p.add_argument(
        "--dashboard", default="dashboard.html", help="HTML dashboard output file"
    )
    demo_p.set_defaults(func=cmd_demo)

    # Benchmark subcommand
    bench_p = sub.add_parser(
        "benchmark", help="Run side-by-side comparison across all routing strategies"
    )
    bench_p.add_argument(
        "--requests", type=int, default=30, help="Number of requests per strategy"
    )
    bench_p.add_argument(
        "--failure-rate", type=float, default=0.05, help="Simulated transient failure rate"
    )
    bench_p.add_argument(
        "--metrics", default="benchmark_metrics.jsonl", help="Metrics output file"
    )
    bench_p.add_argument(
        "--dashboard", default="benchmark_dashboard.html", help="HTML dashboard output file"
    )
    bench_p.set_defaults(func=cmd_benchmark)

    # Inspect subcommand
    inspect_p = sub.add_parser("inspect", help="Inspect an existing metrics JSONL log file")
    inspect_p.add_argument("metrics", help="Path to JSONL metrics file")
    inspect_p.set_defaults(func=cmd_inspect)

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
