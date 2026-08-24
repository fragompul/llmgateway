from pathlib import Path

from llmgateway.cli import main


def test_cli_demo_writes_metrics_and_dashboard(tmp_path, capsys):
    metrics_path = tmp_path / "metrics.jsonl"
    dashboard_path = tmp_path / "dashboard.html"

    main(
        [
            "demo",
            "--requests",
            "10",
            "--strategy",
            "cost",
            "--failure-rate",
            "0.0",
            "--circuit-breaker",
            "--metrics",
            str(metrics_path),
            "--dashboard",
            str(dashboard_path),
        ]
    )

    captured = capsys.readouterr()
    assert "succeeded" in captured.out
    assert metrics_path.exists()
    assert dashboard_path.exists()
    assert len(metrics_path.read_text(encoding="utf-8").strip().splitlines()) == 10


def test_cli_demo_all_strategies_run_without_error(tmp_path):
    for strategy in ["cost", "latency", "quality", "weighted", "adaptive", "cascade"]:
        main(
            [
                "demo",
                "--requests",
                "3",
                "--strategy",
                strategy,
                "--failure-rate",
                "0.0",
                "--metrics",
                str(tmp_path / f"{strategy}.jsonl"),
                "--dashboard",
                str(tmp_path / f"{strategy}.html"),
            ]
        )
        assert Path(tmp_path / f"{strategy}.html").exists()


def test_cli_benchmark_subcommand(tmp_path, capsys):
    metrics_path = tmp_path / "bench_metrics.jsonl"
    dashboard_path = tmp_path / "bench_dashboard.html"

    main(
        [
            "benchmark",
            "--requests",
            "4",
            "--failure-rate",
            "0.0",
            "--metrics",
            str(metrics_path),
            "--dashboard",
            str(dashboard_path),
        ]
    )

    captured = capsys.readouterr()
    assert "Executing Strategy Benchmark" in captured.out
    assert "CostOptimizedStrategy" in captured.out
    assert "AdaptiveRoutingStrategy" in captured.out
    assert metrics_path.exists()
    assert dashboard_path.exists()


def test_cli_inspect_subcommand(tmp_path, capsys):
    metrics_path = tmp_path / "inspect_metrics.jsonl"
    # Create sample metrics first via demo
    main(
        [
            "demo",
            "--requests",
            "5",
            "--strategy",
            "weighted",
            "--failure-rate",
            "0.0",
            "--metrics",
            str(metrics_path),
            "--dashboard",
            str(tmp_path / "dummy.html"),
        ]
    )

    # Inspect it
    main(["inspect", str(metrics_path)])
    captured = capsys.readouterr()
    assert "Metrics Telemetry Inspection" in captured.out
