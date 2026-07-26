# llmgateway

[![CI](https://github.com/fragompul/llmgateway/actions/workflows/ci.yml/badge.svg)](https://github.com/fragompul/llmgateway/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/lint-ruff-informational)](https://github.com/astral-sh/ruff)

A multi-provider LLM gateway: routes each request to the best model
across providers by **cost**, **latency**, **quality**, or a tunable
blend of all three, with automatic **fallback** on failure and a
self-contained **metrics dashboard** — zero required third-party
dependencies.

## The problem

Teams calling LLMs in production almost always end up needing more than
one model:

- **Cost varies by 40x or more** between the cheapest and most capable
  models — routing every request to the flagship model is the single
  most common source of an LLM bill nobody wanted.
- **A single provider is a single point of failure.** An outage, a rate
  limit, or a regional incident on one provider shouldn't take down the
  whole feature if a comparable model on another provider could have
  served the request.
- **The cost/latency/quality tradeoff is usually hardcoded as an
  afterthought** — a `if cheap_mode:` flag — rather than an explicit,
  swappable policy that can differ per route or be tuned without a
  redeploy.

`llmgateway` packages routing, fallback, and metrics as a small library
that makes this tradeoff explicit and observable.

## Architecture

```mermaid
flowchart LR
    Request --> Gateway["LLMGateway"]
    Registry["Model registry"] --> Gateway
    Gateway --> Strategy["RoutingStrategy\n(Cost/Latency/Quality/Weighted)"]
    Strategy --> Client["Model call"]
    Client -->|fail| Strategy
    Client -->|success| Metrics["MetricsStore"] --> Dashboard["dashboard.html"]
```

See [`docs/architecture.md`](docs/architecture.md) for the fallback flow
and design rationale.

## Installation

```bash
pip install -e ".[dev]"
```

## Quickstart

```python
from llmgateway import LLMGateway, MODEL_REGISTRY, MockModelClient, WeightedScoreStrategy

models = list(MODEL_REGISTRY.values())
clients = {m.name: MockModelClient(m, seed=i) for i, m in enumerate(models)}

gateway = LLMGateway(
    models, clients,
    strategy=WeightedScoreStrategy(cost_weight=1.0, latency_weight=1.0, quality_weight=1.5),
)

response = gateway.route("Summarize this earnings report in three bullet points.")
print(response.model, response.cost_usd, response.latency_ms)
```

Swap `MockModelClient` for a real provider SDK call — `LLMGateway` only
depends on a `.call(prompt) -> ClientResponse` interface.

### Compare routing strategies

```python
from llmgateway import CostOptimizedStrategy, QualityOptimizedStrategy

cheap_gateway = LLMGateway(models, clients, CostOptimizedStrategy())
best_gateway = LLMGateway(models, clients, QualityOptimizedStrategy())
```

### Generate the metrics dashboard

```python
from llmgateway import write_dashboard

write_dashboard(metrics_store.load(), "dashboard.html")
```

### CLI

```bash
llmgateway demo --requests 50 --strategy weighted --dashboard dashboard.html
```

Full runnable examples in [`examples/`](examples/):

```bash
python examples/basic_routing.py         # single request with fallback
python examples/compare_strategies.py    # same prompts, four strategies, different models chosen
python examples/generate_dashboard.py    # batch of requests -> dashboard.html
```

## Key design decisions

- **`RoutingStrategy` is a one-method interface** — `LLMGateway` never
  branches on which strategy is active; adding a new policy is a new
  class, not a gateway change.
- **`WeightedScoreStrategy` normalizes cost/latency within the candidate
  set** (min-max), so weight configurations stay meaningful even as the
  model registry changes.
- **Fallback re-invokes the strategy on the shrunk candidate pool**, so
  a cost-optimized gateway falls back to the next-*cheapest* model, not
  an arbitrary one.
- **Failed calls aren't billed** — matching how providers actually charge.
- **The dashboard is one static HTML file** — no server, no JS framework,
  easy to attach to a CI artifact and trivial to test.

## Why this matters

The gap between "call an LLM" and "run an LLM-backed feature in
production" is routing, reliability, and cost visibility — the same gap
that turned single-cloud-provider dependence into a solved problem for
infrastructure a decade ago. Making the cost/latency/quality tradeoff an
explicit, swappable policy — instead of a hardcoded model string — is
what lets a team change that tradeoff per route, per customer tier, or
per incident, without a code review turning into a philosophical debate
about which model is "the good one."

## Development

```bash
pip install -e ".[dev]"
ruff check src tests examples
mypy src
pytest --cov=llmgateway --cov-report=term-missing
```

## License

[MIT](LICENSE)

## Author

**Francisco Javier Gómez Pulido**

*AI Lead @ AAPEX | Double Degree in Mathematics & Computer Science | Master's in Artificial Intelligence*

📫 **Let's connect:**
* **LinkedIn:** [linkedin.com/in/frangomezpulido](https://www.linkedin.com/in/frangomezpulido)
* **GitHub:** [github.com/fragompul](https://github.com/fragompul)
* **Email:** [frangomezpulido2002@gmail.com](mailto:frangomezpulido2002@gmail.com)

---
*If you find this repository interesting or useful, feel free to ⭐ star it!*
