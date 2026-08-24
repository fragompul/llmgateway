import asyncio
import io
import json
from unittest.mock import MagicMock, patch

from llmgateway.providers import (
    MODEL_REGISTRY,
    AsyncModelClient,
    HttpModelClient,
    MockModelClient,
    ModelClient,
    ModelSpec,
)


def test_model_spec_cost_scales_with_tokens():
    model = ModelSpec(
        name="test-model",
        provider="test",
        cost_per_1m_input=2.0,
        cost_per_1m_output=4.0,
        baseline_latency_ms=100,
        quality_score=0.9,
    )
    assert model.cost(1_000_000, 1_000_000) == 6.0
    assert model.cost(500_000, 500_000) == 3.0
    assert model.context_window == 128_000


def test_model_registry_has_expected_models():
    assert "claude-opus-4-8" in MODEL_REGISTRY
    assert "claude-haiku-4-5" in MODEL_REGISTRY
    assert "gpt-4o-mini" in MODEL_REGISTRY
    assert MODEL_REGISTRY["claude-opus-4-8"].quality_score == 0.97


def test_mock_model_client_implements_protocols():
    model = MODEL_REGISTRY["claude-haiku-4-5"]
    client = MockModelClient(model, seed=42)
    assert isinstance(client, ModelClient)
    assert isinstance(client, AsyncModelClient)


def test_mock_model_client_is_deterministic_for_same_seed():
    model = MODEL_REGISTRY["claude-haiku-4-5"]
    client1 = MockModelClient(model, seed=42)
    client2 = MockModelClient(model, seed=42)

    response1 = client1.call("hello world")
    response2 = client2.call("hello world")

    assert response1.tokens_in == response2.tokens_in
    assert response1.latency_ms == response2.latency_ms
    assert response1.success == response2.success
    assert response1.output == response2.output


def test_mock_model_client_respects_failure_rate():
    model = MODEL_REGISTRY["claude-haiku-4-5"]
    client = MockModelClient(model, seed=1, failure_rate=1.0)
    response = client.call("hello")
    assert response.success is False
    assert response.output == ""
    assert response.error_message is not None
    assert "Simulated upstream error" in response.error_message


def test_mock_model_client_never_fails_with_zero_failure_rate():
    model = MODEL_REGISTRY["claude-haiku-4-5"]
    client = MockModelClient(model, seed=1, failure_rate=0.0)
    for _ in range(20):
        assert client.call("hello").success is True


def test_mock_model_client_fixed_latency():
    model = MODEL_REGISTRY["claude-haiku-4-5"]
    client = MockModelClient(model, fixed_latency_ms=123.45)
    resp = client.call("test prompt")
    assert resp.latency_ms == 123.45


def test_mock_model_client_async_call():
    model = MODEL_REGISTRY["claude-haiku-4-5"]
    client = MockModelClient(model, fixed_latency_ms=10.0)

    async def run():
        return await client.call_async("async test prompt")

    resp = asyncio.run(run())
    assert resp.success is True
    assert "[claude-haiku-4-5]" in resp.output


def test_http_model_client_success():
    client = HttpModelClient(
        api_url="https://api.openai.com/v1/chat/completions",
        api_key="test-key",
        model_name="gpt-4o",
    )
    fake_payload = {
        "choices": [{"message": {"content": "Hello from mock HTTP"}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }
    fake_response = io.BytesIO(json.dumps(fake_payload).encode("utf-8"))
    mock_urlopen = MagicMock()
    mock_urlopen.return_value.__enter__.return_value = fake_response

    with patch("urllib.request.urlopen", mock_urlopen):
        resp = client.call("Say hello")

    assert resp.success is True
    assert resp.output == "Hello from mock HTTP"
    assert resp.tokens_in == 10
    assert resp.tokens_out == 5
    assert resp.latency_ms > 0


def test_http_model_client_failure_handling():
    client = HttpModelClient(
        api_url="https://api.example.com/v1/chat/completions",
        api_key="test-key",
        model_name="gpt-4o",
    )

    with patch("urllib.request.urlopen", side_effect=TimeoutError("Connection timed out")):
        resp = client.call("Say hello")

    assert resp.success is False
    assert resp.output == ""
    assert resp.error_message is not None
    assert "Connection timed out" in resp.error_message


def test_http_model_client_async_execution():
    client = HttpModelClient(
        api_url="https://api.openai.com/v1/chat/completions",
        api_key="test-key",
        model_name="gpt-4o",
    )
    fake_payload = {
        "choices": [{"message": {"content": "Async mock response"}}],
        "usage": {"prompt_tokens": 8, "completion_tokens": 4},
    }
    fake_response = io.BytesIO(json.dumps(fake_payload).encode("utf-8"))
    mock_urlopen = MagicMock()
    mock_urlopen.return_value.__enter__.return_value = fake_response

    with patch("urllib.request.urlopen", mock_urlopen):
        resp = asyncio.run(client.call_async("Async test"))

    assert resp.success is True
    assert resp.output == "Async mock response"
