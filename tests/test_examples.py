"""Runs the example scripts as integration tests so they can't silently rot."""

import importlib
import sys
from pathlib import Path

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"
sys.path.insert(0, str(EXAMPLES_DIR))


def _load(module_name: str):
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
    content = dashboard_path.read_text()
    assert "LLM Gateway Dashboard" in content
