"""Append-only request metrics, percentile latencies, and multi-dimensional aggregation."""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass
class RequestRecord:
    """Telemetry record for a single model execution attempt."""

    model: str
    provider: str
    strategy: str
    cost_usd: float
    latency_ms: float
    success: bool
    attempts: int
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    tokens_in: int = 0
    tokens_out: int = 0
    error_message: str | None = None
    timestamp: str = field(default_factory=lambda: datetime.now(UTC).isoformat())


@dataclass
class ModelStats:
    """Aggregated operational statistics for a specific model."""

    model: str
    provider: str
    requests: int
    success_rate: float
    total_cost_usd: float
    avg_latency_ms: float
    p50_latency_ms: float = 0.0
    p90_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    p99_latency_ms: float = 0.0
    total_tokens_in: int = 0
    total_tokens_out: int = 0
    fallback_count: int = 0


def _percentile(data: list[float], p: float) -> float:
    """Calculates the p-th percentile (0-100) using linear interpolation."""
    if not data:
        return 0.0
    sorted_data = sorted(data)
    if len(sorted_data) == 1:
        return sorted_data[0]
    k = (len(sorted_data) - 1) * (p / 100.0)
    floor_idx = int(k)
    ceil_idx = min(floor_idx + 1, len(sorted_data) - 1)
    weight = k - floor_idx
    return sorted_data[floor_idx] * (1.0 - weight) + sorted_data[ceil_idx] * weight


class MetricsStore:
    """High-throughput append-only JSONL metrics repository."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, record: RequestRecord) -> None:
        """Appends a single telemetry record safely to the JSONL file."""
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(record)) + "\n")

    def load(self) -> list[RequestRecord]:
        """Loads and parses all records, skipping any corrupted or blank lines."""
        if not self.path.exists():
            return []
        records: list[RequestRecord] = []
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    records.append(RequestRecord(**data))
                except (json.JSONDecodeError, TypeError):
                    # Gracefully skip malformed entries
                    continue
        return records

    def clear(self) -> None:
        """Removes the underlying metrics log file."""
        if self.path.exists():
            self.path.unlink()


def aggregate_by_model(records: list[RequestRecord]) -> list[ModelStats]:
    """Computes comprehensive per-model statistics including latency percentiles."""
    by_model: dict[str, list[RequestRecord]] = {}
    for record in records:
        by_model.setdefault(record.model, []).append(record)

    stats: list[ModelStats] = []
    for model, model_records in by_model.items():
        n = len(model_records)
        latencies = [r.latency_ms for r in model_records]
        successes = sum(1 for r in model_records if r.success)
        fallbacks = sum(1 for r in model_records if r.attempts > 1)

        stats.append(
            ModelStats(
                model=model,
                provider=model_records[0].provider,
                requests=n,
                success_rate=successes / n,
                total_cost_usd=sum(r.cost_usd for r in model_records),
                avg_latency_ms=sum(latencies) / n,
                p50_latency_ms=_percentile(latencies, 50.0),
                p90_latency_ms=_percentile(latencies, 90.0),
                p95_latency_ms=_percentile(latencies, 95.0),
                p99_latency_ms=_percentile(latencies, 99.0),
                total_tokens_in=sum(r.tokens_in for r in model_records),
                total_tokens_out=sum(r.tokens_out for r in model_records),
                fallback_count=fallbacks,
            )
        )
    stats.sort(key=lambda s: s.requests, reverse=True)
    return stats


def aggregate_by_strategy(records: list[RequestRecord]) -> dict[str, dict[str, Any]]:
    """Aggregates metrics grouped by routing strategy for comparative analysis."""
    by_strat: dict[str, list[RequestRecord]] = {}
    for r in records:
        by_strat.setdefault(r.strategy, []).append(r)

    summary: dict[str, dict[str, Any]] = {}
    for strat, strat_records in by_strat.items():
        n = len(strat_records)
        latencies = [r.latency_ms for r in strat_records]
        summary[strat] = {
            "requests": n,
            "success_rate": sum(1 for r in strat_records if r.success) / n,
            "total_cost_usd": sum(r.cost_usd for r in strat_records),
            "avg_latency_ms": sum(latencies) / n,
            "p95_latency_ms": _percentile(latencies, 95.0),
            "models_used": sorted({r.model for r in strat_records}),
        }
    return summary
