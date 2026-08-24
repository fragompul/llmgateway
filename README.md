# llmgateway

[![CI](https://github.com/fragompul/llmgateway/actions/workflows/ci.yml/badge.svg)](https://github.com/fragompul/llmgateway/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/lint-ruff-informational)](https://github.com/astral-sh/ruff)
[![Type Checked: mypy](https://img.shields.io/badge/type_check-mypy_strict-brightgreen)](https://mypy-lang.org/)

**Production-grade multi-provider LLM gateway:** intelligent cost/latency/quality routing, automatic fallback, circuit breakers, dynamic EWMA performance tracking, async batch processing, and a zero-dependency metrics dashboard — built with pure standard library Python.

---

## The Production LLM Challenge

Deploying generative AI features into production exposes fundamental infrastructure challenges:

1. **Massive Cost Disparity (40x–100x Spread):** Calling flagship reasoning models for simple classification or summarization is the single largest driver of budget overruns.
2. **Provider Single-Point-of-Failure (SPOF):** Upstream API outages, regional network partitions, and rate limit storms take down downstream services if cross-provider fallback isn't automated.
3. **Static Hardcoded Routing Anti-Patterns:** Codebases littered with `if cheap_mode:` or static model strings prevent dynamic traffic shifting during latency spikes or provider degradation.
4. **Tail Latency Invisibility:** Mean latency hides severe P95/P99 latency degradation that violates enterprise SLAs.

`llmgateway` solves this by decoupling routing policies, fault tolerance, and observability into a lightweight, extensible architecture.

---

## Architecture & Request Flow

```mermaid
flowchart LR
    Request["Incoming Request\n(Prompt, Constraints)"] --> Gateway["LLMGateway / AsyncLLMGateway"]
    Breaker{"Circuit Breaker\nActive?"} -->|Closed/Half-Open| Strategy["RoutingStrategy\n(Cost / Latency / Quality / Weighted / Adaptive / Cascade)"]
    Gateway --> Breaker
    Strategy --> Client["Model Client\n(HttpModelClient / MockModelClient)"]
    Client -->|Fail / Outage| Fallback["Circuit Breaker Update\nShrink Pool & Re-Route"]
    Fallback --> Strategy
    Client -->|Success| Metrics["MetricsStore (JSONL)\n(P50/P90/P95/P99 Percentiles)"]
    Metrics --> Dashboard["Standalone Dashboard\n(Responsive Light/Dark HTML)"]
```

---

## Key Features

- **6 Pluggable Routing Strategies:**
  - `CostOptimizedStrategy`: Minimizes estimated USD spend per request.
  - `LatencyOptimizedStrategy`: Minimizes response time using catalog baselines.
  - `QualityOptimizedStrategy`: Prioritizes empirical benchmark capabilities.
  - `WeightedScoreStrategy`: Tunable composite score using intra-set min-max normalization.
  - `AdaptiveRoutingStrategy` (EWMA): Dynamically measures live response times and shifts traffic away from degrading providers in real time.
  - `FallbackCascadeStrategy`: Deterministic priority tiers with fallback cascades.
- **Circuit Breaker Pattern:** Tracks consecutive failures per provider (`CLOSED`, `OPEN`, `HALF_OPEN`) to fast-fail dead endpoints and eliminate wasted retry latency.
- **Sync & Async Engine (`LLMGateway` & `AsyncLLMGateway`):** Native async support with bounded concurrency semaphores for high-throughput batch workloads.
- **Zero Required External Dependencies:** Pure Python standard library implementation (`urllib.request`, `asyncio`, `dataclasses`, `json`).
- **Telemetry & Self-Contained Dashboard:** Append-only JSONL event store, percentile computation (P50, P90, P95, P99), token volume accounting, and a self-contained responsive HTML/CSS dashboard.

---

## Strategy Comparison & Trade-Off Matrix

| Strategy | Primary Optimization | Responds to Live Degradation | Ideal Workload / Use Case |
| :--- | :--- | :---: | :--- |
| **`CostOptimized`** | Minimum \$ / request | No | Offline batch processing, embeddings, ETL extraction |
| **`LatencyOptimized`** | Minimum catalog ms | No | Interactive autocomplete, real-time voice agents |
| **`QualityOptimized`** | Maximum eval score | No | Complex multi-step reasoning, medical/legal analysis |
| **`WeightedScore`** | Tunable trade-off blend | No | General consumer applications balancing SLA and spend |
| **`AdaptiveRouting`** | Real-time EWMA latency | **Yes** | High-traffic production APIs with volatile provider SLAs |
| **`FallbackCascade`** | Explicit provider tier | No | Enterprise compliance pinning (e.g. primary vs secondary) |

---

## Quickstart

### 1. Installation

```bash
pip install -e ".[dev]"
```

### 2. Basic Routing with Automatic Fallback

```python
from llmgateway import LLMGateway, MODEL_REGISTRY, MockModelClient, WeightedScoreStrategy

models = list(MODEL_REGISTRY.values())
clients = {m.name: MockModelClient(m, seed=i) for i, m in enumerate(models)}

gateway = LLMGateway(
    models=models,
    clients=clients,
    strategy=WeightedScoreStrategy(cost_weight=1.0, latency_weight=1.0, quality_weight=1.5),
    enable_circuit_breaker=True,
)

response = gateway.route("Summarize this quarterly earnings report in three bullet points.")
print(f"Routed to: {response.model} | Cost: ${response.cost_usd:.5f} | Latency: {response.latency_ms:.0f}ms")
```

### 3. Adaptive Dynamic Routing (EWMA)

```python
from llmgateway import LLMGateway, MODEL_REGISTRY, MockModelClient, AdaptiveRoutingStrategy

# Automatically detects latency spikes and shifts traffic in real time
strategy = AdaptiveRoutingStrategy(alpha=0.4, latency_weight=3.0, cost_weight=1.0)
gateway = LLMGateway(list(MODEL_REGISTRY.values()), clients, strategy=strategy)

# Calls automatically update the strategy's internal EWMA weights
response = gateway.route("Classify this incoming customer ticket.")
```

### 4. Asynchronous Batch Processing

```python
import asyncio
from llmgateway import AsyncLLMGateway, MODEL_REGISTRY, MockModelClient, CostOptimizedStrategy

async def process_batch():
    gateway = AsyncLLMGateway(list(MODEL_REGISTRY.values()), clients, CostOptimizedStrategy())
    prompts = [f"Classify ticket #{i}" for i in range(50)]
    
    # Process concurrently with bounded concurrency limit of 10
    responses = await gateway.route_batch(prompts, concurrency_limit=10)
    print(f"Processed {len(responses)} requests concurrently.")

asyncio.run(process_batch())
```

### 5. Connecting Real Provider Endpoints

Use `HttpModelClient` for OpenAI, Anthropic, Ollama, or vLLM endpoints with zero extra dependencies:

```python
from llmgateway import HttpModelClient, LLMGateway, MODEL_REGISTRY, WeightedScoreStrategy

clients = {
    "gpt-4o-mini": HttpModelClient(
        api_url="https://api.openai.com/v1/chat/completions",
        api_key="your-openai-key",
        model_name="gpt-4o-mini",
    ),
    "claude-haiku-4-5": HttpModelClient(
        api_url="https://api.anthropic.com/v1/messages",
        api_key="your-anthropic-key",
        model_name="claude-haiku-4-5",
    ),
}
```

---

## CLI & Observability Tools

The CLI provides synthetic stress testing, comparative strategy benchmarking, and offline log inspection.

```bash
# 1. Run a 50-request demo with circuit breaker protection and render dashboard.html
llmgateway demo --requests 50 --strategy adaptive --dashboard dashboard.html

# 2. Execute side-by-side benchmark comparing all strategies on identical workload
llmgateway benchmark --requests 20 --dashboard benchmark.html

# 3. Inspect an existing metrics JSONL log directly in the terminal
llmgateway inspect gateway_metrics.jsonl
```

Runnable scripts in [`examples/`](examples/):
- [`examples/basic_routing.py`](examples/basic_routing.py): Core single-request routing with fallback.
- [`examples/compare_strategies.py`](examples/compare_strategies.py): Side-by-side strategy trade-off comparison.
- [`examples/adaptive_routing.py`](examples/adaptive_routing.py): Dynamic traffic shifting during provider latency spikes.
- [`examples/circuit_breaker_demo.py`](examples/circuit_breaker_demo.py): Outage simulation, circuit tripping, and recovery.
- [`examples/async_routing.py`](examples/async_routing.py): High-concurrency async batch processing.
- [`examples/generate_dashboard.py`](examples/generate_dashboard.py): Synthetic telemetry batch to HTML dashboard.

---

## Key Design Principles

1. **One-Method Interface Boundary:** `LLMGateway` never switches on strategy types. Adding new policies (e.g. contextual bandits, data-residency compliance) is purely additive.
2. **Min-Max Intra-Candidate Normalization:** Normalizing within the active candidate set prevents weight distortion across vastly different model pricing scales.
3. **Strategy-Preserving Fallback:** During failure, the gateway re-invokes `strategy.select(remaining)` rather than falling back down an arbitrary list.
4. **Billing Correctness:** Failed attempts that produce no tokens are recorded with $\$0.00$ cost, mirroring real cloud billing.
5. **Zero-Dependency Static Artifacts:** The metrics dashboard is a single self-contained HTML file that opens offline, attaches to CI artifacts, and supports automatic dark mode.

---

## Development & Quality Assurance

```bash
# Install development dependencies
pip install -e ".[dev]"

# Format and linting
ruff format src tests examples
ruff check src tests examples

# Static type checking
mypy src

# Run test suite with strict coverage enforcement
pytest --cov=llmgateway --cov-report=term-missing --cov-fail-under=90
```

---

## License

[MIT](LICENSE)

---

## Author

**Francisco Javier Gómez Pulido**

*AI Lead @ AAPEX | Double Degree in Mathematics & Computer Science | Master's in Artificial Intelligence*

📫 **Let's connect:**
* **LinkedIn:** [linkedin.com/in/frangomezpulido](https://www.linkedin.com/in/frangomezpulido)
* **GitHub:** [github.com/fragompul](https://github.com/fragompul)
* **Email:** [frangomezpulido2002@gmail.com](mailto:frangomezpulido2002@gmail.com)

---
*If you find this repository interesting or useful, feel free to ⭐ star it!*
