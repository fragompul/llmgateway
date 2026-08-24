from llmgateway.metrics import (
    MetricsStore,
    RequestRecord,
    _percentile,
    aggregate_by_model,
    aggregate_by_strategy,
)


def test_percentile_calculations():
    assert _percentile([], 50) == 0.0
    assert _percentile([100.0], 50) == 100.0

    data = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert _percentile(data, 0.0) == 10.0
    assert _percentile(data, 50.0) == 30.0
    assert _percentile(data, 100.0) == 50.0
    assert _percentile(data, 90.0) == 46.0


def test_metrics_store_records_and_reloads(tmp_path):
    store = MetricsStore(tmp_path / "metrics.jsonl")
    store.record(
        RequestRecord(
            model="m1",
            provider="p",
            strategy="s",
            cost_usd=0.01,
            latency_ms=100,
            success=True,
            attempts=1,
            tokens_in=50,
            tokens_out=25,
        )
    )
    store.record(
        RequestRecord(
            model="m2",
            provider="p",
            strategy="s",
            cost_usd=0.02,
            latency_ms=200,
            success=False,
            attempts=2,
            error_message="timeout",
        )
    )

    records = store.load()

    assert len(records) == 2
    assert records[0].model == "m1"
    assert records[0].tokens_in == 50
    assert records[1].success is False
    assert records[1].attempts == 2
    assert records[1].error_message == "timeout"


def test_metrics_store_handles_corrupt_lines(tmp_path):
    log_file = tmp_path / "metrics.jsonl"
    log_file.write_text(
        '{"model": "m1", "provider": "p", "strategy": "s", "cost_usd": 0.01, "latency_ms": 100, "success": true, "attempts": 1}\nINVALID_JSON_HERE\n\n',
        encoding="utf-8",
    )
    store = MetricsStore(log_file)
    records = store.load()
    assert len(records) == 1
    assert records[0].model == "m1"


def test_metrics_store_load_missing_file_returns_empty(tmp_path):
    store = MetricsStore(tmp_path / "missing.jsonl")
    assert store.load() == []


def test_metrics_store_clear(tmp_path):
    store = MetricsStore(tmp_path / "metrics.jsonl")
    store.record(
        RequestRecord(
            model="m1",
            provider="p",
            strategy="s",
            cost_usd=0.01,
            latency_ms=100,
            success=True,
            attempts=1,
        )
    )
    assert len(store.load()) == 1
    store.clear()
    assert len(store.load()) == 0


def test_aggregate_by_model_computes_correct_stats():
    records = [
        RequestRecord(
            model="m1",
            provider="p",
            strategy="s",
            cost_usd=0.01,
            latency_ms=100,
            success=True,
            attempts=1,
            tokens_in=10,
            tokens_out=20,
        ),
        RequestRecord(
            model="m1",
            provider="p",
            strategy="s",
            cost_usd=0.02,
            latency_ms=200,
            success=False,
            attempts=2,
            tokens_in=10,
            tokens_out=0,
        ),
        RequestRecord(
            model="m2",
            provider="p",
            strategy="s",
            cost_usd=0.05,
            latency_ms=50,
            success=True,
            attempts=1,
            tokens_in=5,
            tokens_out=15,
        ),
    ]

    stats = aggregate_by_model(records)
    by_model = {s.model: s for s in stats}

    assert by_model["m1"].requests == 2
    assert by_model["m1"].success_rate == 0.5
    assert by_model["m1"].total_cost_usd == 0.03
    assert by_model["m1"].avg_latency_ms == 150.0
    assert by_model["m1"].p50_latency_ms == 150.0
    assert by_model["m1"].total_tokens_in == 20
    assert by_model["m1"].total_tokens_out == 20
    assert by_model["m1"].fallback_count == 1
    assert by_model["m2"].requests == 1
    assert by_model["m2"].success_rate == 1.0


def test_aggregate_by_strategy_computes_summary():
    records = [
        RequestRecord(
            model="m1",
            provider="p",
            strategy="cost",
            cost_usd=0.01,
            latency_ms=100,
            success=True,
            attempts=1,
        ),
        RequestRecord(
            model="m2",
            provider="p",
            strategy="quality",
            cost_usd=0.05,
            latency_ms=500,
            success=True,
            attempts=1,
        ),
    ]
    summary = aggregate_by_strategy(records)
    assert "cost" in summary
    assert "quality" in summary
    assert summary["cost"]["requests"] == 1
    assert summary["quality"]["total_cost_usd"] == 0.05


def test_aggregate_by_model_empty_input_returns_empty_list():
    assert aggregate_by_model([]) == []
