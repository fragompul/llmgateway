from pathlib import Path

from llmgateway.cli import main


def test_cli_demo_writes_metrics_and_dashboard(tmp_path, capsys):
    metrics_path = tmp_path / "metrics.jsonl"
    dashboard_path = tmp_path / "dashboard.html"

    main(
        [
            "demo",
            "--requests",
            "20",
            "--strategy",
            "cost",
            "--failure-rate",
            "0.0",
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
    assert len(metrics_path.read_text().strip().splitlines()) == 20


def test_cli_demo_all_strategies_run_without_error(tmp_path):
    for strategy in ["cost", "latency", "quality", "weighted"]:
        main(
            [
                "demo",
                "--requests",
                "5",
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
