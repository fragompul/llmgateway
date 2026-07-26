from llmgateway.dashboard import generate_dashboard_html, write_dashboard
from llmgateway.metrics import RequestRecord

RECORDS = [
    RequestRecord(model="m1", provider="p1", strategy="s", cost_usd=0.01, latency_ms=100, success=True, attempts=1),
    RequestRecord(model="m2", provider="p2", strategy="s", cost_usd=0.02, latency_ms=200, success=False, attempts=1),
]


def test_generate_dashboard_html_contains_key_sections():
    html_output = generate_dashboard_html(RECORDS)

    assert "<html" in html_output
    assert "LLM Gateway Dashboard" in html_output
    assert "Total cost by model" in html_output
    assert "Average latency by model" in html_output
    assert "m1" in html_output
    assert "m2" in html_output


def test_generate_dashboard_html_escapes_model_names():
    malicious_records = [
        RequestRecord(
            model="<script>alert(1)</script>", provider="p", strategy="s",
            cost_usd=0.0, latency_ms=1.0, success=True, attempts=1,
        )
    ]
    html_output = generate_dashboard_html(malicious_records)
    assert "<script>alert(1)</script>" not in html_output
    assert "&lt;script&gt;" in html_output


def test_generate_dashboard_html_handles_empty_records():
    html_output = generate_dashboard_html([])
    assert "No data." in html_output
    assert "0%" in html_output or "success rate" in html_output.lower()


def test_write_dashboard_creates_file(tmp_path):
    output_path = tmp_path / "sub" / "dashboard.html"
    result = write_dashboard(RECORDS, output_path)
    assert result == output_path
    assert output_path.exists()
    assert "LLM Gateway Dashboard" in output_path.read_text()
