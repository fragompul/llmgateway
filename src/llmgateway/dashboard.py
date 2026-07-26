"""Generates a self-contained HTML metrics dashboard from recorded
requests -- no server, no JS framework, no external chart library. A
single static file that opens in any browser and reads correctly in
light or dark mode.
"""

from __future__ import annotations

import html
from pathlib import Path

from llmgateway.metrics import ModelStats, RequestRecord, aggregate_by_model

# Reference palette (see the project's dataviz guidance): a single
# sequential hue (blue) for magnitude bars -- each chart below encodes
# one metric across models, so color carries magnitude, not identity.
_STYLE = """
:root { color-scheme: light; }
body {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  background: #fcfcfb;
  color: #0b0b0b;
  margin: 0;
  padding: 2rem;
}
@media (prefers-color-scheme: dark) {
  body { background: #1a1a19; color: #ffffff; }
  .muted { color: #c3c2b7 !important; }
  .card { background: #24231f !important; border-color: #34332e !important; }
  .tile { border-color: #34332e !important; }
  .bar-track { background: #34332e !important; }
  .bar-fill { background: #3987e5 !important; }
  th, td { border-color: #34332e !important; }
}
h1 { font-size: 1.5rem; margin-bottom: 0.25rem; }
.muted { color: #52514e; font-size: 0.9rem; }
.tiles { display: flex; gap: 1rem; flex-wrap: wrap; margin: 1.5rem 0; }
.tile {
  flex: 1 1 180px;
  border: 1px solid #e4e2da;
  border-radius: 8px;
  padding: 1rem;
}
.tile .value { font-size: 1.75rem; font-weight: 600; }
.tile .label { font-size: 0.85rem; color: #52514e; }
.card { border: 1px solid #e4e2da; border-radius: 8px; padding: 1.25rem; margin-bottom: 1.5rem; }
.bar-row { display: grid; grid-template-columns: 140px 1fr 90px; align-items: center; gap: 0.75rem; margin: 0.5rem 0; }
.bar-track { background: #f0efec; border-radius: 4px; height: 18px; overflow: hidden; }
.bar-fill { background: #2a78d6; height: 100%; border-radius: 4px; }
table { width: 100%; border-collapse: collapse; font-size: 0.9rem; }
th, td { text-align: left; padding: 0.5rem 0.75rem; border-bottom: 1px solid #e4e2da; }
th { color: #52514e; font-weight: 500; }
"""


def _bar_rows(items: list[tuple[str, float]], value_fmt: str) -> str:
    if not items:
        return "<p class='muted'>No data.</p>"
    max_value = max(v for _, v in items) or 1.0
    rows = []
    for label, value in items:
        width_pct = (value / max_value) * 100 if max_value else 0
        rows.append(
            f"<div class='bar-row'>"
            f"<span>{html.escape(label)}</span>"
            f"<div class='bar-track'><div class='bar-fill' style='width:{width_pct:.1f}%'></div></div>"
            f"<span>{value_fmt.format(value)}</span>"
            f"</div>"
        )
    return "\n".join(rows)


def _table(stats: list[ModelStats]) -> str:
    if not stats:
        return "<p class='muted'>No data.</p>"
    rows = "\n".join(
        f"<tr><td>{html.escape(s.model)}</td><td>{html.escape(s.provider)}</td>"
        f"<td>{s.requests}</td><td>{s.success_rate:.0%}</td>"
        f"<td>${s.total_cost_usd:.4f}</td><td>{s.avg_latency_ms:.0f} ms</td></tr>"
        for s in stats
    )
    return (
        "<table><thead><tr><th>Model</th><th>Provider</th><th>Requests</th>"
        "<th>Success rate</th><th>Total cost</th><th>Avg latency</th></tr></thead>"
        f"<tbody>{rows}</tbody></table>"
    )


def generate_dashboard_html(records: list[RequestRecord]) -> str:
    stats = aggregate_by_model(records)

    total_requests = len(records)
    total_cost = sum(r.cost_usd for r in records)
    success_rate = (sum(1 for r in records if r.success) / total_requests) if total_requests else 0.0
    avg_latency = (sum(r.latency_ms for r in records) / total_requests) if total_requests else 0.0

    cost_bars = _bar_rows([(s.model, s.total_cost_usd) for s in stats], "${:.4f}")
    latency_bars = _bar_rows([(s.model, s.avg_latency_ms) for s in stats], "{:.0f} ms")
    table_html = _table(stats)

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>LLM Gateway Dashboard</title>
<style>{_STYLE}</style>
</head>
<body>
<h1>LLM Gateway Dashboard</h1>
<p class="muted">Cost, latency, and reliability across every model the gateway routed to.</p>

<div class="tiles">
  <div class="tile"><div class="value">{total_requests}</div><div class="label">Total requests</div></div>
  <div class="tile"><div class="value">${total_cost:.4f}</div><div class="label">Total cost</div></div>
  <div class="tile"><div class="value">{success_rate:.0%}</div><div class="label">Success rate</div></div>
  <div class="tile"><div class="value">{avg_latency:.0f} ms</div><div class="label">Avg latency</div></div>
</div>

<div class="card">
  <h2>Total cost by model</h2>
  {cost_bars}
</div>

<div class="card">
  <h2>Average latency by model</h2>
  {latency_bars}
</div>

<div class="card">
  <h2>Per-model summary</h2>
  {table_html}
</div>

</body>
</html>
"""


def write_dashboard(records: list[RequestRecord], output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(generate_dashboard_html(records), encoding="utf-8")
    return path
