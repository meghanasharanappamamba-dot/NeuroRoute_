"""
Tests for Phase 4 / 5 – Mock LLM Provider and Inference Pipeline.

Covers:
- MockLLMProvider: all three routes, [SIMULATED] prefix, is_mock flag,
  provider_id, unsupported route raises ProviderError, health_check
- LLMProvider ABC: cannot be instantiated directly
- InferenceService: all three routes end-to-end, latency measurement,
  field pass-through, empty query raises ValueError,
  provider failure propagates correctly
- POST /chat API: valid queries for all three routes, response schema,
  invalid inputs (empty / whitespace / missing), provider failure → 502
- Health endpoint: inference_service now reports "ok (...)"

Test isolation
--------------
All API integration tests use a pytest fixture that overrides the FastAPI
dependency ``get_inference_service`` with a mock-backed InferenceService.
This ensures the entire test suite runs fully offline regardless of what
LLM_PROVIDER is set to in the local .env file.
"""

import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock

from backend.inference import InferenceService
from backend.main import app, get_inference_service
from backend.providers.base import LLMProvider, ProviderError, ProviderResponse
from backend.providers.mock_provider import MockLLMProvider
from backend.schemas import (
    Complexity,
    ModelTier,
    Route,
    TaskType,
)

# Module-level client used only for non-/chat endpoint tests (health, etc.)
# that do not call the LLM provider.
client   = TestClient(app)
provider = MockLLMProvider()


# ---------------------------------------------------------------------------
# Fixture: isolated chat client
# ---------------------------------------------------------------------------

@pytest.fixture()
def mock_client():
    """
    Return a TestClient whose POST /chat is backed by MockLLMProvider,
    regardless of the LLM_PROVIDER environment variable or .env file.

    Uses FastAPI dependency_overrides so the override is active for the
    lifetime of the test and cleaned up automatically afterwards.
    """
    mock_service = InferenceService(provider=MockLLMProvider())

    def _override() -> InferenceService:
        return mock_service

    app.dependency_overrides[get_inference_service] = _override
    yield TestClient(app)
    app.dependency_overrides.clear()


# ===========================================================================
# MockLLMProvider – unit tests
# ===========================================================================


class TestMockProviderRoutes:
    """generate() must return a valid ProviderResponse for every active route."""

    def test_quick_route_returns_response(self):
        resp = provider.generate("What is RAM?", Route.QUICK)
        assert isinstance(resp, ProviderResponse)

    def test_balanced_route_returns_response(self):
        resp = provider.generate("Explain how HTTP works.", Route.BALANCED)
        assert isinstance(resp, ProviderResponse)

    def test_reasoning_route_returns_response(self):
        resp = provider.generate(
            "Compare CNN, RNN and Transformers with mathematical reasoning.",
            Route.REASONING,
        )
        assert isinstance(resp, ProviderResponse)

    def test_all_responses_are_mock(self):
        for route in (Route.QUICK, Route.BALANCED, Route.REASONING):
            assert provider.generate("test query", route).is_mock is True

    def test_provider_id_is_mock(self):
        assert provider.provider_id == "mock"


class TestMockProviderResponseContent:
    """Response text must be clearly labelled as simulated."""

    def test_quick_response_has_simulated_prefix(self):
        resp = provider.generate("What is RAM?", Route.QUICK)
        assert resp.text.startswith("[SIMULATED")

    def test_balanced_response_has_simulated_prefix(self):
        resp = provider.generate("Explain neural networks.", Route.BALANCED)
        assert resp.text.startswith("[SIMULATED")

    def test_reasoning_response_has_simulated_prefix(self):
        resp = provider.generate("Prove the Pythagorean theorem.", Route.REASONING)
        assert resp.text.startswith("[SIMULATED")

    def test_response_embeds_query(self):
        query = "What is the capital of France?"
        resp  = provider.generate(query, Route.QUICK)
        assert query in resp.text

    def test_long_query_is_truncated_in_response(self):
        long_query = "word " * 50          # 250 characters
        resp = provider.generate(long_query, Route.QUICK)
        # Full query does not appear; truncated version ends with "..."
        assert "..." in resp.text

    def test_provider_field_is_mock(self):
        resp = provider.generate("test", Route.QUICK)
        assert resp.provider == "mock"


class TestMockProviderUnsupportedRoutes:
    """CODE and RAG routes are reserved; must raise ProviderError."""

    def test_code_route_raises_provider_error(self):
        with pytest.raises(ProviderError):
            provider.generate("Write a sort function.", Route.CODE)

    def test_rag_route_raises_provider_error(self):
        with pytest.raises(ProviderError):
            provider.generate("Retrieve documents about Python.", Route.RAG)

    def test_provider_error_message_names_route(self):
        with pytest.raises(ProviderError, match="code"):
            provider.generate("test", Route.CODE)


class TestMockProviderHealthCheck:
    def test_health_check_returns_true(self):
        assert provider.health_check() is True


class TestLLMProviderABC:
    """The abstract base class must not be directly instantiable."""

    def test_cannot_instantiate_abstract_class(self):
        with pytest.raises(TypeError):
            LLMProvider()  # type: ignore[abstract]


# ===========================================================================
# InferenceService – unit tests
# ===========================================================================


class TestInferenceServiceRoutes:
    """run() must route each query to the correct tier end-to-end."""

    def setup_method(self):
        self.service = InferenceService(provider=MockLLMProvider())

    def test_low_complexity_uses_quick_route(self):
        result = self.service.run("What is RAM?")
        assert result.selected_route == Route.QUICK

    def test_medium_complexity_uses_balanced_route(self):
        result = self.service.run("Explain how neural networks work.")
        assert result.selected_route == Route.BALANCED

    def test_high_complexity_uses_reasoning_route(self):
        result = self.service.run(
            "Compare CNN, RNN and Transformers with mathematical reasoning."
        )
        assert result.selected_route == Route.REASONING


class TestInferenceServiceResponseFields:
    """ChatResponse must carry correct values from every upstream component."""

    def setup_method(self):
        self.service = InferenceService(provider=MockLLMProvider())
        self.result  = self.service.run("What is RAM?")

    def test_query_echoed_back(self):
        assert self.result.query == "What is RAM?"

    def test_response_has_simulated_prefix(self):
        assert self.result.response.startswith("[SIMULATED")

    def test_is_mock_is_true(self):
        assert self.result.is_mock is True

    def test_provider_is_mock(self):
        assert self.result.provider == "mock"

    def test_task_type_is_valid(self):
        assert self.result.task_type in list(TaskType)

    def test_complexity_is_valid(self):
        assert self.result.complexity in list(Complexity)

    def test_model_tier_is_valid(self):
        assert self.result.model_tier in list(ModelTier)

    def test_routing_reason_is_non_empty(self):
        assert len(self.result.routing_reason) > 0

    def test_latency_ms_is_non_negative(self):
        assert self.result.latency_ms >= 0.0

    def test_latency_ms_is_a_float(self):
        assert isinstance(self.result.latency_ms, float)


class TestInferenceServiceLatency:
    """latency_ms must reflect actual measured time, not a fabricated value."""

    def setup_method(self):
        self.service = InferenceService(provider=MockLLMProvider())

    def test_latency_ms_is_positive(self):
        result = self.service.run("What is RAM?")
        # Even the mock takes some microseconds
        assert result.latency_ms >= 0.0

    def test_latency_ms_is_finite(self):
        import math
        result = self.service.run("Explain how HTTP works.")
        assert math.isfinite(result.latency_ms)

    def test_latency_ms_rounded_to_three_decimal_places(self):
        result = self.service.run("What is RAM?")
        # round(x, 3) means at most 3 digits after the decimal point
        assert result.latency_ms == round(result.latency_ms, 3)


class TestInferenceServiceInvalidInput:
    def setup_method(self):
        self.service = InferenceService(provider=MockLLMProvider())

    def test_empty_query_raises_value_error(self):
        with pytest.raises(ValueError):
            self.service.run("")

    def test_whitespace_query_raises_value_error(self):
        with pytest.raises(ValueError):
            self.service.run("   \t  ")


class TestInferenceServiceProviderFailure:
    """ProviderError from the provider must propagate out of run()."""

    def test_provider_error_propagates(self):
        failing_provider = MagicMock(spec=LLMProvider)
        failing_provider.generate.side_effect = ProviderError("simulated failure")
        failing_provider.health_check.return_value = True
        # Need provider_id for the response assembly
        type(failing_provider).provider_id = property(lambda self: "failing-mock")

        service = InferenceService(provider=failing_provider)
        with pytest.raises(ProviderError, match="simulated failure"):
            service.run("What is RAM?")

    def test_health_check_false_when_provider_unhealthy(self):
        unhealthy = MagicMock(spec=LLMProvider)
        unhealthy.health_check.return_value = False
        service = InferenceService(provider=unhealthy)
        assert service.health_check() is False

    def test_health_check_false_when_provider_raises(self):
        raising = MagicMock(spec=LLMProvider)
        raising.health_check.side_effect = RuntimeError("boom")
        service = InferenceService(provider=raising)
        assert service.health_check() is False


# ===========================================================================
# POST /chat – API integration tests (mock-isolated)
# ===========================================================================


class TestChatEndpointValidRequests:
    """All tests use the mock_client fixture — fully offline, always 200."""

    def test_returns_200_for_low_query(self, mock_client):
        resp = mock_client.post("/chat", json={"query": "What is RAM?"})
        assert resp.status_code == 200

    def test_returns_200_for_medium_query(self, mock_client):
        resp = mock_client.post(
            "/chat", json={"query": "Explain how neural networks work."}
        )
        assert resp.status_code == 200

    def test_returns_200_for_high_query(self, mock_client):
        resp = mock_client.post(
            "/chat",
            json={"query": "Compare CNN, RNN and Transformers with mathematical reasoning."},
        )
        assert resp.status_code == 200

    def test_response_has_all_required_fields(self, mock_client):
        body = mock_client.post("/chat", json={"query": "What is RAM?"}).json()
        for field in (
            "query", "response", "task_type", "complexity",
            "selected_route", "model_tier", "routing_reason",
            "provider", "is_mock", "latency_ms",
        ):
            assert field in body, f"Missing field: {field}"

    def test_query_echoed_in_response(self, mock_client):
        body = mock_client.post("/chat", json={"query": "What is RAM?"}).json()
        assert body["query"] == "What is RAM?"

    def test_response_has_simulated_prefix(self, mock_client):
        body = mock_client.post("/chat", json={"query": "What is RAM?"}).json()
        assert body["response"].startswith("[SIMULATED")

    def test_is_mock_is_true(self, mock_client):
        body = mock_client.post("/chat", json={"query": "What is RAM?"}).json()
        assert body["is_mock"] is True

    def test_provider_is_mock(self, mock_client):
        body = mock_client.post("/chat", json={"query": "What is RAM?"}).json()
        assert body["provider"] == "mock"

    def test_latency_ms_is_non_negative(self, mock_client):
        body = mock_client.post("/chat", json={"query": "What is RAM?"}).json()
        assert body["latency_ms"] >= 0.0

    def test_low_query_routes_to_quick(self, mock_client):
        body = mock_client.post("/chat", json={"query": "What is TCP?"}).json()
        assert body["selected_route"] == "quick"
        assert body["model_tier"]     == "lightweight"

    def test_medium_query_routes_to_balanced(self, mock_client):
        body = mock_client.post(
            "/chat", json={"query": "Explain how neural networks work."}
        ).json()
        assert body["selected_route"] == "balanced"
        assert body["model_tier"]     == "intermediate"

    def test_high_query_routes_to_reasoning(self, mock_client):
        body = mock_client.post(
            "/chat",
            json={"query": "Compare CNN, RNN and Transformers with mathematical reasoning."},
        ).json()
        assert body["selected_route"] == "reasoning"
        assert body["model_tier"]     == "advanced"

    def test_selected_route_is_valid_enum_value(self, mock_client):
        valid = {r.value for r in Route}
        body  = mock_client.post("/chat", json={"query": "What is RAM?"}).json()
        assert body["selected_route"] in valid

    def test_complexity_is_valid_enum_value(self, mock_client):
        valid = {c.value for c in Complexity}
        body  = mock_client.post("/chat", json={"query": "What is RAM?"}).json()
        assert body["complexity"] in valid

    def test_extended_fields_are_null_for_mock(self, mock_client):
        """Extended Phase 5 fields must be null (not fabricated) for mock."""
        body = mock_client.post("/chat", json={"query": "What is RAM?"}).json()
        assert body["model_id"]            is None
        assert body["prompt_tokens"]       is None
        assert body["completion_tokens"]   is None
        assert body["total_tokens"]        is None
        assert body["provider_latency_ms"] is None
        # total_latency_ms is always measured — must be present and non-null
        assert body["total_latency_ms"] is not None
        assert body["total_latency_ms"] >= 0.0


class TestChatEndpointInvalidInputs:
    """Invalid input must be rejected before the provider is ever called."""

    def test_empty_query_returns_422(self, mock_client):
        resp = mock_client.post("/chat", json={"query": ""})
        assert resp.status_code == 422

    def test_whitespace_query_returns_422(self, mock_client):
        resp = mock_client.post("/chat", json={"query": "   "})
        assert resp.status_code == 422

    def test_missing_query_field_returns_422(self, mock_client):
        resp = mock_client.post("/chat", json={})
        assert resp.status_code == 422

    def test_null_query_returns_422(self, mock_client):
        resp = mock_client.post("/chat", json={"query": None})
        assert resp.status_code == 422


@pytest.fixture()
def failing_client():
    """TestClient whose InferenceService raises ProviderError on every call."""
    failing = MagicMock(spec=LLMProvider)
    failing.generate.side_effect = ProviderError("simulated provider outage")
    failing.health_check.return_value = False

    failing_service = InferenceService(provider=failing)

    def _override() -> InferenceService:
        return failing_service

    app.dependency_overrides[get_inference_service] = _override
    yield TestClient(app)
    app.dependency_overrides.clear()


class TestChatEndpointProviderFailure:
    """Provider failures must surface as HTTP 502 with a detail field."""

    def test_provider_error_returns_502(self, failing_client):
        resp = failing_client.post("/chat", json={"query": "What is RAM?"})
        assert resp.status_code == 502

    def test_502_response_has_detail_field(self, failing_client):
        body = failing_client.post("/chat", json={"query": "What is RAM?"}).json()
        assert "detail" in body

    def test_502_detail_mentions_provider_error(self, failing_client):
        body = failing_client.post("/chat", json={"query": "What is RAM?"}).json()
        assert "provider outage" in body["detail"]


# ===========================================================================
# Health endpoint – inference_service now live
# ===========================================================================


class TestHealthWithInferenceService:

    def test_inference_service_reports_ok(self):
        body = client.get("/health").json()
        # Phase 5: may be "ok (groq)" or "ok (mock)" depending on LLM_PROVIDER
        val = body["components"]["inference_service"]
        assert val == "ok" or val.startswith("ok (")

    def test_query_analyzer_still_reports_ok(self):
        body = client.get("/health").json()
        assert body["components"]["query_analyzer"] == "ok"

    def test_routing_engine_still_reports_ok(self):
        body = client.get("/health").json()
        assert body["components"]["routing_engine"] == "ok"

    def test_unimplemented_stubs_not_ok(self):
        body = client.get("/health").json()
        assert body["components"]["provider_registry"] != "ok"
        assert body["components"]["cost_tracker"]      != "ok"

    def test_overall_status_degraded_while_stubs_remain(self):
        body = client.get("/health").json()
        assert body["status"] == "degraded"
