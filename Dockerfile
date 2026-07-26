FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src/ src/
COPY examples/ examples/

RUN pip install --no-cache-dir .

CMD ["llmgateway", "demo", "--requests", "50", "--strategy", "weighted", "--metrics", "/tmp/gateway_metrics.jsonl", "--dashboard", "/tmp/dashboard.html"]
