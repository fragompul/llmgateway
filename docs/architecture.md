# LLMGateway Architecture Reference

A technical deep-dive into the architectural patterns, component interactions, and engineering trade-offs powering `llmgateway`.

---

## 1. End-to-End System Architecture

```mermaid
flowchart TB
    subgraph ClientLayer["Client Ingestion"]
        Req["User Request (Prompt, Constraints)"]
    end

    subgraph GatewayCore["LLMGateway / AsyncLLMGateway Engine"]
        Filter["Candidate Filter\n(min_quality, max_cost)"]
        BreakerCheck{"Circuit Breaker\nAvailable?"}
        StratRouter["RoutingStrategy.select()\n(Cost / Latency / Quality / Weighted / Adaptive / Cascade)"]
        Dispatch["Model Client Dispatch\n(Sync call / Async call_async)"]
        FeedbackLoop["Feedback Hook\n(Update EWMA Latency & Error Stats)"]
        FallbackEval{"Execution\nSuccess?"}
        FallbackTrigger["Remove Model from Candidates\nIncrement Attempt Counter"]
    end

    subgraph OutageProtection["Resilience Subsystem"]
        CB["CircuitBreaker\n(CLOSED -> OPEN -> HALF_OPEN)"]
    end

    subgraph Providers["Provider Adapters"]
        HTTPClient["HttpModelClient (urllib REST)"]
        MockClient["MockModelClient (Deterministic Sim)"]
    end

    subgraph Observability["Telemetry & Observability"]
        Metrics["MetricsStore (Append-Only JSONL)"]
        Agg["Aggregation Engine\n(P50, P90, P95, P99 Percentiles)"]
        Dashboard["Self-Contained Dashboard\n(Responsive Light/Dark HTML)"]
    end

    Req --> Filter
    Filter --> BreakerCheck
    BreakerCheck -- "Yes (Closed/Half-Open)" --> StratRouter
    BreakerCheck -- "No (Tripped Open)" --> StratRouter
    StratRouter --> Dispatch
    Dispatch --> HTTPClient & MockClient
    HTTPClient & MockClient --> FallbackEval

    FallbackEval -- "Success" --> FeedbackLoop
    FallbackEval -- "Failure" --> CB
    CB --> FeedbackLoop
    FeedbackLoop --> Metrics
    FallbackEval -- "Failure & Attempts < Max" --> FallbackTrigger
    FallbackTrigger --> StratRouter

    Metrics --> Agg --> Dashboard
```

---

## 2. Resilience: Circuit Breaker State Machine

When an upstream model provider suffers a total outage or rate limit storms, traditional retry loops waste critical latency trying doomed endpoints repeatedly. `CircuitBreaker` isolates failing providers and fast-fails requests to preserve user response time.

```mermaid
stateDiagram-v2
    [*] --> CLOSED : Initial State (Healthy)

    CLOSED --> OPEN : Consecutive failures >= failure_threshold (e.g. 3)
    note right of OPEN
      Fast-fails attempts immediately.
      Skips candidate during routing to avoid wasted latency.
    end note

    OPEN --> HALF_OPEN : recovery_timeout seconds elapse (e.g. 30s)
    note right of HALF_OPEN
      Allows single trial probe request
      to test if upstream has recovered.
    end note

    HALF_OPEN --> CLOSED : Trial probe succeeds (>= half_open_success_threshold)
    HALF_OPEN --> OPEN : Trial probe fails
```

---

## 3. Adaptive EWMA Latency Routing

Static routing policies rely strictly on catalog baselines, making them blind to transient network jitter, queue congestion, or cloud region degradations. `AdaptiveRoutingStrategy` continuously adjusts candidates using an **Exponentially Weighted Moving Average (EWMA)** feedback loop.

$$\text{EWMA}_{t} = \alpha \cdot \text{Latency}_{\text{observed}} + (1 - \alpha) \cdot \text{EWMA}_{t-1}$$

```mermaid
sequenceDiagram
    autonumber
    participant App as Application
    participant Gateway as LLMGateway
    participant Adaptive as AdaptiveRoutingStrategy (EWMA)
    participant Provider as Model Client (e.g. OpenAI / Anthropic)
    participant Telemetry as MetricsStore

    App->>Gateway: route(prompt)
    Gateway->>Adaptive: select(candidates)
    Adaptive-->>Gateway: Chosen Model (e.g. gpt-4o-mini)
    Gateway->>Provider: call(prompt)
    Provider-->>Gateway: Response (latency: 3200ms - Spiked!)
    Gateway->>Adaptive: feedback(model, 3200ms, success=True)
    Note over Adaptive: Updates EWMA score for gpt-4o-mini.<br/>Next request shifts preference to claude-haiku-4-5.
    Gateway->>Telemetry: record(RequestRecord)
    Gateway-->>App: GatewayResponse
```

---

## 4. Key Engineering Decisions & Rationale

### 1. Strategy Pattern via Decoupled Policy Interface
* **Design**: `RoutingStrategy` defines a single abstract method `select(candidates)` and an optional `feedback(...)` hook.
* **Rationale**: The gateway engine never contains `if strategy == 'cost'` branches. Adding new routing algorithms (e.g., Thompson Sampling, contextual bandits, SLA budget managers) is accomplished by subclassing `RoutingStrategy` without touching existing gateway code.

### 2. Intra-Candidate Set Min-Max Normalization
* **Design**: `WeightedScoreStrategy` and `AdaptiveRoutingStrategy` normalize cost and latency dynamically within the active candidate pool $[0, 1]$:
  $$\text{Score}_{\text{cost}} = 1 - \frac{\text{cost} - \min(\text{costs})}{\max(\text{costs}) - \min(\text{costs})}$$
* **Rationale**: Normalizing within candidate sets ensures that configured weights remain balanced and meaningful even when model pricing spans multiple orders of magnitude ($0.15/M to $25.00/M).

### 3. Dynamic Strategy-Aware Fallback
* **Design**: When a model invocation fails, the failed model is removed from the remaining candidate list and `strategy.select(remaining)` is re-invoked.
* **Rationale**: Rather than falling back down a static, hardcoded list, a cost-optimized gateway falls back to the *next cheapest* model, while a latency-optimized gateway falls back to the *next fastest* model, maintaining the developer's architectural intent.

### 4. Zero Required External Runtime Dependencies
* **Design**: Implemented using the Python Standard Library only (`urllib.request`, `dataclasses`, `asyncio`, `json`, `time`, `pathlib`).
* **Rationale**: Eliminates supply-chain bloat, minimizes container image size, avoids dependency conflicts in enterprise environments, and delivers maximum performance.

### 5. Tail Latency & Percentile Telemetry
* **Design**: `MetricsStore` and `aggregate_by_model` compute P50, P90, P95, and P99 percentiles along with average latency and token consumption.
* **Rationale**: Average latency hides catastrophic tail latency spikes (e.g. P95/P99). Production observability requires percentile distributions to ensure strict SLA compliance.
