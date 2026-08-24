"""Runs all example scripts as integration tests to prevent code rot."""

import importlib
import sys
from pathlib import Path
from typing import Any

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"
sys.path.insert(0, str(EXAMPLES_DIR))


def _load(module_name: str) -> Any:
    return importlib.import_module(module_name)


def test_basic_routing_example_picks_cheapest_model():
    module = _load("basic_routing")
    model = module.main()
    assert model == "gpt-4o-mini"  # cheapest in the registry


def test_compare_strategies_example_shows_different_choices():
    module = _load("compare_strategies")
    results = module.main()
    assert set(results) == {"cost", "latency", "quality", "weighted"}
    assert results["cost"]["models_used"] == ["gpt-4o-mini"]
    assert results["quality"]["models_used"] == ["claude-opus-4-8"]


def test_generate_dashboard_example_writes_valid_html():
    module = _load("generate_dashboard")
    dashboard_path = module.main()
    assert dashboard_path.exists()
    content = dashboard_path.read_text(encoding="utf-8")
    assert "LLM Gateway Dashboard" in content


def test_adaptive_routing_example_shifts_traffic():
    module = _load("adaptive_routing")
    history = module.main()
    assert len(history) == 8
    # Early requests picked fast baseline models
    assert history[0] in {"gpt-4o-mini", "claude-haiku-4-5"}
    # Later requests shifted away from degraded models
    assert history[-1] not in {"gpt-4o-mini", "claude-haiku-4-5"}


def test_circuit_breaker_example_trips_and_bypasses():
    module = _load("circuit_breaker_demo")
    history = module.main()
    assert len(history) == 5
    # First 2 requests had fallback attempts (attempts=2)
    assert history[0][1] == 2
    assert history[1][1] == 2
    # Subsequent requests fast-failed the failing endpoint (attempts=1)
    assert history[2][1] == 1
    assert history[3][1] == 1


def test_async_routing_example_completes_batch():
    module = _load("async_routing")
    count = module.main()
    assert count == 25
