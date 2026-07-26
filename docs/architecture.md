# Architecture

## Routing flow

```mermaid
flowchart TB
    Request["Incoming request"] --> Gateway["LLMGateway.route()"]
    Registry["MODEL_REGISTRY\n(models + pricing)"] --> Gateway
    Gateway --> Strategy["RoutingStrategy.select()\n(Cost / Latency / Quality / Weighted)"]
    Strategy --> Client["Model client call"]
    Client -->|success| Metrics["MetricsStore"]
    Client -->|failure| Fallback["Remove model, retry\nwith next-best candidate"]
    Fallback --> Strategy
    Metrics --> Dashboard["generate_dashboard_html()"]
```

## Strategy comparison

```mermaid
flowchart LR
    Cost["CostOptimizedStrategy\nminimize $/request"]
    Latency["LatencyOptimizedStrategy\nminimize ms"]
    Quality["QualityOptimizedStrategy\nmaximize quality_score"]
    Weighted["WeightedScoreStrategy\ntunable blend of all three"]
```

## Design decisions

- **`RoutingStrategy` is a one-method interface.** `LLMGateway` never
  branches on "which strategy is this" — it calls `.select(candidates)`
  and moves on. Adding a new policy (a bandit that learns from observed
  latency, a strategy that pins requests to a specific provider for
  compliance reasons) is a new class, not a change to the gateway.
- **`WeightedScoreStrategy` normalizes cost and latency *within the
  candidate set*, not against a global scale.** Min-max normalization
  means the weights are comparable regardless of the absolute price
  range of the models in play — adding a new, much more expensive model
  to the registry doesn't silently change what "cost-heavy" means for
  existing weight configurations.
- **Fallback removes the failed model from the candidate pool and
  re-invokes the strategy**, rather than iterating a fixed list — so a
  cost-optimized gateway falls back to the *next-cheapest* model, not an
  arbitrary one, preserving the strategy's intent even during a failure.
- **Failed calls aren't billed.** A model that returns an error hasn't
  produced a completion, so recording its cost as the full token cost
  would overstate real spend — matching how providers actually bill.
- **The dashboard is a single static HTML file, not a live server.**
  Zero moving parts to deploy, easy to attach to a CI artifact or email,
  and trivially testable (assert the generated string contains what it
  should) without spinning up an HTTP server in the test suite.
