from llmgateway.metrics import MetricsStore, RequestRecord, aggregate_by_model


def test_metrics_store_records_and_reloads(tmp_path):
    store = MetricsStore(tmp_path / "metrics.jsonl")
    store.record(RequestRecord(model="m1", provider="p", strategy="s", cost_usd=0.01, latency_ms=100, success=True, attempts=1))
    store.record(RequestRecord(model="m2", provider="p", strategy="s", cost_usd=0.02, latency_ms=200, success=False, attempts=1))

    records = store.load()

    assert len(records) == 2
    assert records[0].model == "m1"
    assert records[1].success is False


def test_metrics_store_load_missing_file_returns_empty(tmp_path):
    store = MetricsStore(tmp_path / "missing.jsonl")
    assert store.load() == []


def test_aggregate_by_model_computes_correct_stats():
    records = [
        RequestRecord(model="m1", provider="p", strategy="s", cost_usd=0.01, latency_ms=100, success=True, attempts=1),
        RequestRecord(model="m1", provider="p", strategy="s", cost_usd=0.02, latency_ms=200, success=False, attempts=1),
        RequestRecord(model="m2", provider="p", strategy="s", cost_usd=0.05, latency_ms=50, success=True, attempts=1),
    ]

    stats = aggregate_by_model(records)
    by_model = {s.model: s for s in stats}

    assert by_model["m1"].requests == 2
    assert by_model["m1"].success_rate == 0.5
    assert by_model["m1"].total_cost_usd == 0.03
    assert by_model["m1"].avg_latency_ms == 150
    assert by_model["m2"].requests == 1
    assert by_model["m2"].success_rate == 1.0


def test_aggregate_by_model_empty_input_returns_empty_list():
    assert aggregate_by_model([]) == []
