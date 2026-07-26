"""Append-only request metrics, plus per-model aggregation for the dashboard."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path


@dataclass
class RequestRecord:
    model: str
    provider: str
    strategy: str
    cost_usd: float
    latency_ms: float
    success: bool
    attempts: int
    timestamp: str = field(default_factory=lambda: datetime.now(UTC).isoformat())


@dataclass
class ModelStats:
    model: str
    provider: str
    requests: int
    success_rate: float
    total_cost_usd: float
    avg_latency_ms: float


class MetricsStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, record: RequestRecord) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(record)) + "\n")

    def load(self) -> list[RequestRecord]:
        if not self.path.exists():
            return []
        records = []
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(RequestRecord(**json.loads(line)))
        return records


def aggregate_by_model(records: list[RequestRecord]) -> list[ModelStats]:
    by_model: dict[str, list[RequestRecord]] = {}
    for record in records:
        by_model.setdefault(record.model, []).append(record)

    stats = []
    for model, model_records in by_model.items():
        n = len(model_records)
        stats.append(
            ModelStats(
                model=model,
                provider=model_records[0].provider,
                requests=n,
                success_rate=sum(1 for r in model_records if r.success) / n,
                total_cost_usd=sum(r.cost_usd for r in model_records),
                avg_latency_ms=sum(r.latency_ms for r in model_records) / n,
            )
        )
    stats.sort(key=lambda s: s.requests, reverse=True)
    return stats
