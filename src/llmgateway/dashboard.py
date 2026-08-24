"""Generates a self-contained HTML metrics dashboard from recorded requests.

Features:
- Zero external runtime dependencies (pure HTML/CSS).
- Automatic light/dark mode responsive theme.
- P50, P90, P95, and P99 latency distribution breakdown.
- Cost, token volume, and strategy comparison analytics.
"""

from __future__ import annotations

import html
from pathlib import Path

from llmgateway.metrics import (
    ModelStats,
    RequestRecord,
    _percentile,
    aggregate_by_model,
    aggregate_by_strategy,
)

_STYLE = """
:root {
  --bg: #f8fafc;
  --card-bg: #ffffff;
  --border: #e2e8f0;
  --text-main: #0f172a;
  --text-muted: #64748b;
  --primary: #2563eb;
  --primary-subtle: #dbeafe;
  --accent-purple: #7c3aed;
  --accent-emerald: #059669;
  --bar-track: #f1f5f9;
  --success: #10b981;
  --warning: #f59e0b;
  --font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  color-scheme: light dark;
}

@media (prefers-color-scheme: dark) {
  :root {
    --bg: #0b0f19;
    --card-bg: #111827;
    --border: #1f2937;
    --text-main: #f8fafc;
    --text-muted: #94a3b8;
    --primary: #3b82f6;
    --primary-subtle: #1e293b;
    --bar-track: #1e293b;
  }
}

* { box-sizing: border-box; }
body {
  font-family: var(--font-family);
  background: var(--bg);
  color: var(--text-main);
  margin: 0;
  padding: 2.5rem 2rem;
  line-height: 1.5;
}

.container { max-width: 1200px; margin: 0 auto; }

header { margin-bottom: 2rem; }
h1 { font-size: 1.85rem; font-weight: 700; margin: 0 0 0.5rem 0; letter-spacing: -0.025em; }
.subtitle { color: var(--text-muted); font-size: 0.95rem; margin: 0; }

.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
  gap: 1rem;
  margin-bottom: 2rem;
}

.kpi-card {
  background: var(--card-bg);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 1.25rem;
  box-shadow: 0 1px 3px rgba(0,0,0,0.04);
}
.kpi-value { font-size: 1.75rem; font-weight: 700; color: var(--text-main); line-height: 1.2; }
.kpi-label { font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--text-muted); margin-top: 0.25rem; }

.cards-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(520px, 1fr));
  gap: 1.5rem;
  margin-bottom: 2rem;
}

@media (max-width: 768px) {
  .cards-grid { grid-template-columns: 1fr; }
}

.card {
  background: var(--card-bg);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 1.5rem;
  box-shadow: 0 1px 3px rgba(0,0,0,0.04);
  margin-bottom: 1.5rem;
}

.card h2 {
  font-size: 1.15rem;
  font-weight: 600;
  margin: 0 0 1.25rem 0;
  letter-spacing: -0.01em;
  display: flex;
  align-items: center;
  gap: 0.5rem;
}

.bar-row {
  display: grid;
  grid-template-columns: 160px 1fr 90px;
  align-items: center;
  gap: 1rem;
  margin: 0.75rem 0;
  font-size: 0.9rem;
}
.bar-label { font-weight: 500; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.bar-track {
  background: var(--bar-track);
  border-radius: 6px;
  height: 20px;
  overflow: hidden;
  position: relative;
}
.bar-fill {
  background: linear-gradient(90deg, #2563eb, #3b82f6);
  height: 100%;
  border-radius: 6px;
  transition: width 0.3s ease;
}
.bar-fill.purple { background: linear-gradient(90deg, #7c3aed, #8b5cf6); }
.bar-val { text-align: right; font-variant-numeric: tabular-nums; font-weight: 600; }

table { width: 100%; border-collapse: collapse; font-size: 0.875rem; text-align: left; }
th {
  color: var(--text-muted);
  font-weight: 600;
  font-size: 0.75rem;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  padding: 0.75rem 1rem;
  border-bottom: 1px solid var(--border);
  background: var(--bar-track);
}
td {
  padding: 0.75rem 1rem;
  border-bottom: 1px solid var(--border);
  font-variant-numeric: tabular-nums;
}
tr:hover td { background: rgba(0,0,0,0.015); }
.badge {
  display: inline-block;
  padding: 0.15rem 0.5rem;
  border-radius: 9999px;
  font-size: 0.75rem;
  font-weight: 600;
}
.badge-success { background: #d1fae5; color: #065f46; }
.badge-warning { background: #fef3c7; color: #92400e; }
.badge-provider { background: var(--primary-subtle); color: var(--primary); }
"""


def _bar_rows(items: list[tuple[str, float]], value_fmt: str, color_class: str = "") -> str:
    if not items:
        return "<p class='subtitle'>No data recorded.</p>"
    max_val = max(v for _, v in items) or 1.0
    rows = []
    for label, val in items:
        pct = (val / max_val) * 100 if max_val > 0 else 0
        cls = f"bar-fill {color_class}".strip()
        rows.append(
            f"<div class='bar-row'>"
            f"<span class='bar-label' title='{html.escape(label)}'>{html.escape(label)}</span>"
            f"<div class='bar-track'><div class='{cls}' style='width:{pct:.1f}%'></div></div>"
            f"<span class='bar-val'>{value_fmt.format(val)}</span>"
            f"</div>"
        )
    return "\n".join(rows)


def _render_model_table(stats: list[ModelStats]) -> str:
    if not stats:
        return "<p class='subtitle'>No telemetry recorded.</p>"
    rows = []
    for s in stats:
        rate_badge = "badge-success" if s.success_rate >= 0.95 else "badge-warning"
        rows.append(
            f"<tr>"
            f"<td><strong>{html.escape(s.model)}</strong></td>"
            f"<td><span class='badge badge-provider'>{html.escape(s.provider)}</span></td>"
            f"<td>{s.requests}</td>"
            f"<td><span class='badge {rate_badge}'>{s.success_rate:.0%}</span></td>"
            f"<td>${s.total_cost_usd:.5f}</td>"
            f"<td>{s.avg_latency_ms:.0f} ms</td>"
            f"<td>{s.p50_latency_ms:.0f} ms</td>"
            f"<td>{s.p95_latency_ms:.0f} ms</td>"
            f"<td>{s.p99_latency_ms:.0f} ms</td>"
            f"<td>{s.total_tokens_in + s.total_tokens_out:,}</td>"
            f"<td>{s.fallback_count}</td>"
            f"</tr>"
        )
    return (
        "<table><thead><tr>"
        "<th>Model</th><th>Provider</th><th>Requests</th><th>Success</th>"
        "<th>Total Cost</th><th>Avg Latency</th><th>P50</th><th>P95</th><th>P99</th>"
        "<th>Total Tokens</th><th>Fallbacks</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table>"
    )


def _render_strategy_table(records: list[RequestRecord]) -> str:
    strategy_summary = aggregate_by_strategy(records)
    if not strategy_summary:
        return "<p class='subtitle'>No strategy data recorded.</p>"
    rows = []
    for strat, data in strategy_summary.items():
        models_str = ", ".join(data["models_used"])
        rows.append(
            f"<tr>"
            f"<td><strong>{html.escape(strat)}</strong></td>"
            f"<td>{data['requests']}</td>"
            f"<td>{data['success_rate']:.0%}</td>"
            f"<td>${data['total_cost_usd']:.5f}</td>"
            f"<td>{data['avg_latency_ms']:.0f} ms</td>"
            f"<td>{data['p95_latency_ms']:.0f} ms</td>"
            f"<td><span class='subtitle'>{html.escape(models_str)}</span></td>"
            f"</tr>"
        )
    return (
        "<table><thead><tr>"
        "<th>Strategy</th><th>Requests</th><th>Success Rate</th><th>Total Spend</th>"
        "<th>Avg Latency</th><th>P95 Latency</th><th>Models Selected</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table>"
    )


def generate_dashboard_html(records: list[RequestRecord]) -> str:
    """Renders a complete, standalone responsive HTML dashboard from telemetry records."""
    stats = aggregate_by_model(records)

    total_requests = len(records)
    total_cost = sum(r.cost_usd for r in records)
    successes = sum(1 for r in records if r.success)
    success_rate = (successes / total_requests) if total_requests else 0.0
    all_latencies = [r.latency_ms for r in records]
    avg_latency = (sum(all_latencies) / total_requests) if total_requests else 0.0
    p95_latency = _percentile(all_latencies, 95.0) if all_latencies else 0.0
    total_tokens = sum(r.tokens_in + r.tokens_out for r in records)

    cost_bars = _bar_rows([(s.model, s.total_cost_usd) for s in stats], "${:.5f}")
    latency_bars = _bar_rows([(s.model, s.avg_latency_ms) for s in stats], "{:.0f} ms", "purple")
    model_table_html = _render_model_table(stats)
    strategy_table_html = _render_strategy_table(records)

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>LLM Gateway Dashboard</title>
<style>{_STYLE}</style>
</head>
<body>
<div class="container">
  <header>
    <h1>LLM Gateway Dashboard</h1>
    <p class="subtitle">Multi-provider cost, tail latency, reliability, and fallback metrics across all routed requests.</p>
  </header>

  <div class="kpi-grid">
    <div class="kpi-card">
      <div class="kpi-value">{total_requests:,}</div>
      <div class="kpi-label">Total Requests</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-value">${total_cost:.4f}</div>
      <div class="kpi-label">Total Spend (USD)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-value">{success_rate:.1%}</div>
      <div class="kpi-label">Overall Success Rate</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-value">{avg_latency:.0f} ms</div>
      <div class="kpi-label">Avg Latency</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-value">{p95_latency:.0f} ms</div>
      <div class="kpi-label">P95 Latency</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-value">{total_tokens:,}</div>
      <div class="kpi-label">Tokens Processed</div>
    </div>
  </div>

  <div class="cards-grid">
    <div class="card">
      <h2>Total Cost by Model</h2>
      {cost_bars}
    </div>
    <div class="card">
      <h2>Average Latency by Model</h2>
      {latency_bars}
    </div>
  </div>

  <div class="card">
    <h2>Per-Model Performance & Latency Distribution</h2>
    <div style="overflow-x: auto;">
      {model_table_html}
    </div>
  </div>

  <div class="card">
    <h2>Strategy Performance Comparison</h2>
    <div style="overflow-x: auto;">
      {strategy_table_html}
    </div>
  </div>
</div>
</body>
</html>
"""


def write_dashboard(records: list[RequestRecord], output_path: str | Path) -> Path:
    """Generates the HTML dashboard and writes it directly to the designated file path."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(generate_dashboard_html(records), encoding="utf-8")
    return path
