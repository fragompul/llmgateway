from llmgateway.providers import MODEL_REGISTRY, MockModelClient, ModelSpec


def test_model_spec_cost_scales_with_tokens():
    model = ModelSpec(
        name="test-model", provider="test", cost_per_1m_input=2.0, cost_per_1m_output=4.0,
        baseline_latency_ms=100, quality_score=0.9,
    )
    assert model.cost(1_000_000, 1_000_000) == 6.0
    assert model.cost(500_000, 500_000) == 3.0


def test_model_registry_has_expected_models():
    assert "claude-opus-4-8" in MODEL_REGISTRY
    assert "claude-haiku-4-5" in MODEL_REGISTRY
    assert "gpt-4o-mini" in MODEL_REGISTRY


def test_mock_model_client_is_deterministic_for_same_seed():
    model = MODEL_REGISTRY["claude-haiku-4-5"]
    client1 = MockModelClient(model, seed=42)
    client2 = MockModelClient(model, seed=42)

    response1 = client1.call("hello world")
    response2 = client2.call("hello world")

    assert response1.tokens_in == response2.tokens_in
    assert response1.latency_ms == response2.latency_ms
    assert response1.success == response2.success


def test_mock_model_client_respects_failure_rate():
    model = MODEL_REGISTRY["claude-haiku-4-5"]
    client = MockModelClient(model, seed=1, failure_rate=1.0)
    response = client.call("hello")
    assert response.success is False
    assert response.output == ""


def test_mock_model_client_never_fails_with_zero_failure_rate():
    model = MODEL_REGISTRY["claude-haiku-4-5"]
    client = MockModelClient(model, seed=1, failure_rate=0.0)
    for _ in range(20):
        assert client.call("hello").success is True
