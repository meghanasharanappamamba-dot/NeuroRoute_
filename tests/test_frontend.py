"""
Tests for the NeuroRoute frontend – Phase 6.

Covers:
- NeuroRouteClient: URL resolution, all four endpoints, every error path
  (unavailable, timeout, rate limit, 4xx, 5xx) — all via mocked requests,
  zero network traffic.
- Helpers: N/A-safe formatting, route/complexity colours, source badge,
  session statistics aggregation (no fabricated metrics).

No real Groq quota is consumed — the FastAPI backend itself is not even
started; ``requests.request`` is patched at the module level.
"""

import pytest
import requests as requests_lib
from unittest.mock import MagicMock, patch

from frontend.api import (
    BackendError,
    BackendRateLimitError,
    BackendRequestError,
    BackendTimeoutError,
    BackendUnavailableError,
    NeuroRouteClient,
)
from frontend.helpers import (
    EXAMPLE_QUERIES,
    complexity_color,
    fmt,
    fmt_ms,
    fmt_tokens,
    inference_source_badge,
    is_real_inference,
    route_color,
    session_stats,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _mock_response(status_code=200, json_data=None, text=""):
    resp = MagicMock()
    resp.status_code = status_code
    resp.text = text or (str(json_data) if json_data else "")
    resp.json.return_value = json_data if json_data is not None else {}
    return resp


def _sample_chat_response(**overrides):
    """A realistic POST /chat response body (mock provider)."""
    body = {
        "query": "What is RAM?",
        "response": "[SIMULATED – QUICK route / lightweight tier]",
        "task_type": "factual",
        "complexity": "LOW",
        "selected_route": "quick",
        "model_tier": "lightweight",
        "routing_reason": "Query classified as 'factual' with LOW complexity.",
        "provider": "mock",
        "is_mock": True,
        "latency_ms": 0.03,
        "model_id": None,
        "prompt_tokens": None,
        "completion_tokens": None,
        "total_tokens": None,
        "provider_latency_ms": None,
        "total_latency_ms": 2.1,
    }
    body.update(overrides)
    return body


# ===========================================================================
# NeuroRouteClient – construction and URL resolution
# ===========================================================================


class TestClientConstruction:

    def test_default_url(self):
        client = NeuroRouteClient()
        assert client.base_url == "http://127.0.0.1:8000"

    def test_explicit_url(self):
        client = NeuroRouteClient(base_url="http://localhost:9000")
        assert client.base_url == "http://localhost:9000"

    def test_trailing_slash_stripped(self):
        client = NeuroRouteClient(base_url="http://localhost:9000/")
        assert client.base_url == "http://localhost:9000"

    def test_env_variable_url(self, monkeypatch):
        monkeypatch.setenv("NEUROROUTE_BACKEND_URL", "http://env-host:1234")
        client = NeuroRouteClient()
        assert client.base_url == "http://env-host:1234"

    def test_explicit_url_overrides_env(self, monkeypatch):
        monkeypatch.setenv("NEUROROUTE_BACKEND_URL", "http://env-host:1234")
        client = NeuroRouteClient(base_url="http://explicit:8000")
        assert client.base_url == "http://explicit:8000"


# ===========================================================================
# NeuroRouteClient – successful endpoint calls
# ===========================================================================


class TestClientSuccessPaths:

    def test_health_returns_json(self):
        client = NeuroRouteClient()
        health = {
            "status": "ok",
            "version": "0.1.0",
            "timestamp": "2026-12-03T00:00:00Z",
            "components": {"inference_service": "ok (groq)"},
        }
        with patch("frontend.api.requests.request",
                   return_value=_mock_response(200, health)):
            result = client.health()
        assert result["status"] == "ok"
        assert result["components"]["inference_service"] == "ok (groq)"

    def test_chat_returns_full_response(self):
        client = NeuroRouteClient()
        body = _sample_chat_response()
        with patch("frontend.api.requests.request",
                   return_value=_mock_response(200, body)):
            result = client.chat("What is RAM?")
        assert result["selected_route"] == "quick"
        assert result["is_mock"] is True
        assert result["total_latency_ms"] == 2.1

    def test_chat_sends_query_in_body(self):
        client = NeuroRouteClient()
        with patch("frontend.api.requests.request",
                   return_value=_mock_response(200, _sample_chat_response())) as m:
            client.chat("my question")
        kwargs = m.call_args.kwargs
        assert kwargs["json"] == {"query": "my question"}

    def test_analyze_sends_query(self):
        client = NeuroRouteClient()
        with patch("frontend.api.requests.request",
                   return_value=_mock_response(200, {"task_type": "factual"})) as m:
            client.analyze("what is tcp")
        assert m.call_args.kwargs["json"] == {"query": "what is tcp"}

    def test_route_sends_query(self):
        client = NeuroRouteClient()
        with patch("frontend.api.requests.request",
                   return_value=_mock_response(200, {"selected_route": "quick"})) as m:
            client.route("what is tcp")
        assert m.call_args.kwargs["json"] == {"query": "what is tcp"}

    def test_requests_target_backend_url(self):
        client = NeuroRouteClient(base_url="http://nr-backend:8000")
        with patch("frontend.api.requests.request",
                   return_value=_mock_response(200, {})) as m:
            client.health()
        assert m.call_args.args[1] == "http://nr-backend:8000/health"

    def test_timeout_is_set_on_request(self):
        client = NeuroRouteClient(timeout=7)
        with patch("frontend.api.requests.request",
                   return_value=_mock_response(200, {})) as m:
            client.health()
        assert m.call_args.kwargs["timeout"] == 7

    def test_never_sends_groq_credentials(self):
        """The client must only ever talk to the backend — no auth headers."""
        client = NeuroRouteClient()
        with patch("frontend.api.requests.request",
                   return_value=_mock_response(200, {})) as m:
            client.chat("test")
        kwargs = m.call_args.kwargs
        assert "headers" not in kwargs or not kwargs.get("headers")
        assert "api_key" not in str(kwargs)


# ===========================================================================
# NeuroRouteClient – error paths
# ===========================================================================


class TestClientErrorPaths:

    def test_connection_error_raises_unavailable(self):
        client = NeuroRouteClient()
        with patch("frontend.api.requests.request",
                   side_effect=requests_lib.exceptions.ConnectionError("refused")):
            with pytest.raises(BackendUnavailableError, match="Cannot reach"):
                client.health()

    def test_timeout_raises_timeout_error(self):
        client = NeuroRouteClient()
        with patch("frontend.api.requests.request",
                   side_effect=requests_lib.exceptions.Timeout("slow")):
            with pytest.raises(BackendTimeoutError, match="did not respond"):
                client.chat("test")

    def test_http_429_raises_rate_limit(self):
        client = NeuroRouteClient()
        with patch("frontend.api.requests.request",
                   return_value=_mock_response(429, {"detail": "slow down"})):
            with pytest.raises(BackendRateLimitError, match="rate limit"):
                client.chat("test")

    def test_http_502_raises_rate_limit(self):
        """502 = provider failure surfaced by the backend."""
        client = NeuroRouteClient()
        with patch("frontend.api.requests.request",
                   return_value=_mock_response(502, {"detail": "provider outage"})):
            with pytest.raises(BackendRateLimitError, match="provider outage"):
                client.chat("test")

    def test_http_400_raises_request_error(self):
        client = NeuroRouteClient()
        with patch("frontend.api.requests.request",
                   return_value=_mock_response(400, {"detail": "bad input"})):
            with pytest.raises(BackendRequestError, match="bad input"):
                client.chat("")

    def test_http_422_raises_request_error(self):
        client = NeuroRouteClient()
        with patch("frontend.api.requests.request",
                   return_value=_mock_response(422, {"detail": "validation"})):
            with pytest.raises(BackendRequestError, match="422"):
                client.chat("")

    def test_http_500_raises_generic_backend_error(self):
        client = NeuroRouteClient()
        with patch("frontend.api.requests.request",
                   return_value=_mock_response(500, {})):
            with pytest.raises(BackendError, match="internal error"):
                client.chat("test")

    def test_generic_request_exception_raises_backend_error(self):
        client = NeuroRouteClient()
        with patch("frontend.api.requests.request",
                   side_effect=requests_lib.exceptions.ChunkedEncodingError("weird")):
            with pytest.raises(BackendError):
                client.chat("test")

    def test_4xx_without_json_detail_still_raises(self):
        client = NeuroRouteClient()
        bad_resp = _mock_response(404, text="not found")
        bad_resp.json.side_effect = ValueError("no json")
        with patch("frontend.api.requests.request", return_value=bad_resp):
            with pytest.raises(BackendRequestError):
                client.chat("test")


# ===========================================================================
# Helpers – route and complexity colours
# ===========================================================================


class TestColors:

    def test_quick_is_green(self):
        assert route_color("quick") == "#22c55e"

    def test_balanced_is_amber(self):
        assert route_color("balanced") == "#f59e0b"

    def test_reasoning_is_purple(self):
        assert route_color("reasoning") == "#a855f7"

    def test_unknown_route_gets_fallback(self):
        assert route_color("nonexistent") == "#64748b"

    def test_none_route_gets_fallback(self):
        assert route_color(None) == "#64748b"

    def test_route_color_case_insensitive(self):
        assert route_color("QUICK") == "#22c55e"
        assert route_color("Reasoning") == "#a855f7"

    def test_complexity_low_is_green(self):
        assert complexity_color("LOW") == "#22c55e"

    def test_complexity_high_is_purple(self):
        assert complexity_color("HIGH") == "#a855f7"


# ===========================================================================
# Helpers – N/A-safe formatting
# ===========================================================================


class TestFormatting:

    def test_fmt_none_is_na(self):
        assert fmt(None) == "N/A"

    def test_fmt_bool_is_na(self):
        assert fmt(True) == "N/A"

    def test_fmt_string_is_na(self):
        assert fmt("not a number") == "N/A"

    def test_fmt_number(self):
        assert fmt(12.34) == "12.3"

    def test_fmt_with_suffix(self):
        assert fmt_ms(150.2) == "150.2 ms"

    def test_fmt_none_with_suffix_is_na(self):
        assert fmt_ms(None) == "N/A"

    def test_fmt_tokens_none_is_na(self):
        assert fmt_tokens(None) == "N/A"

    def test_fmt_tokens_integer(self):
        assert fmt_tokens(1234) == "1,234"

    def test_fmt_tokens_float_truncated_to_int(self):
        assert fmt_tokens(1234.7) == "1,234"

    def test_fmt_tokens_bool_is_na(self):
        assert fmt_tokens(True) == "N/A"

    def test_zero_is_a_valid_number_not_na(self):
        assert fmt(0.0) == "0.0"
        assert fmt_tokens(0) == "0"


class TestInferenceSourceBadge:

    def test_mock_true_is_simulated(self):
        assert inference_source_badge(True) == "SIMULATED"

    def test_mock_false_is_live_ai(self):
        assert inference_source_badge(False) == "LIVE AI"

    def test_none_is_unknown(self):
        assert inference_source_badge(None) == "UNKNOWN"

    def test_is_real_inference_false_for_mock(self):
        assert is_real_inference(_sample_chat_response()) is False

    def test_is_real_inference_true_for_groq(self):
        assert is_real_inference(
            _sample_chat_response(is_mock=False, provider="groq")
        ) is True


# ===========================================================================
# Helpers – session statistics
# ===========================================================================


class TestSessionStats:

    def test_empty_history(self):
        stats = session_stats([])
        assert stats["success_count"] == 0
        assert stats["avg_latency_ms"] is None
        assert stats["total_tokens"] is None
        assert stats["route_distribution"] == {}

    def test_single_successful_inference(self):
        history = [_sample_chat_response(latency_ms=10.0)]
        stats = session_stats(history)
        assert stats["success_count"] == 1
        assert stats["avg_latency_ms"] == 10.0
        assert stats["route_distribution"] == {"quick": 1}
        # mock provider → no tokens → None (not fabricated)
        assert stats["total_tokens"] is None

    def test_multiple_inferences_average(self):
        history = [
            _sample_chat_response(latency_ms=10.0),
            _sample_chat_response(latency_ms=20.0, selected_route="balanced"),
            _sample_chat_response(latency_ms=30.0, selected_route="reasoning"),
        ]
        stats = session_stats(history)
        assert stats["success_count"] == 3
        assert stats["avg_latency_ms"] == 20.0
        assert stats["route_distribution"] == {"quick": 1, "balanced": 1, "reasoning": 1}

    def test_tokens_summed_when_present(self):
        history = [
            _sample_chat_response(total_tokens=100, prompt_tokens=80, completion_tokens=20),
            _sample_chat_response(total_tokens=50, prompt_tokens=40, completion_tokens=10),
        ]
        stats = session_stats(history)
        assert stats["total_tokens"] == 150

    def test_tokens_none_when_any_missing(self):
        """If even one response lacks tokens, the sum is not fabricated."""
        history = [
            _sample_chat_response(total_tokens=100),
            _sample_chat_response(total_tokens=None),
        ]
        stats = session_stats(history)
        assert stats["total_tokens"] is None

    def test_mixed_history_only_counts_complete_entries(self):
        history = [
            _sample_chat_response(latency_ms=10.0),
            {"incomplete": "no response key"},   # failed request, not counted
        ]
        stats = session_stats(history)
        assert stats["success_count"] == 1

    def test_non_dict_entries_ignored(self):
        history = [_sample_chat_response(latency_ms=5.0), "garbage", None]
        stats = session_stats(history)
        assert stats["success_count"] == 1

    def test_avg_latency_none_when_no_latency_data(self):
        history = [_sample_chat_response(latency_ms=None)]
        stats = session_stats(history)
        assert stats["success_count"] == 1
        assert stats["avg_latency_ms"] is None


# ===========================================================================
# Example queries
# ===========================================================================


class TestExampleQueries:

    def test_three_examples(self):
        assert len(EXAMPLE_QUERIES) == 3

    def test_covers_all_complexities(self):
        tiers = {ex["complexity"] for ex in EXAMPLE_QUERIES}
        assert tiers == {"LOW", "MEDIUM", "HIGH"}

    def test_each_has_label_and_query(self):
        for ex in EXAMPLE_QUERIES:
            assert ex["label"]
            assert ex["query"]

    def test_low_example_is_a_short_factual_query(self):
        from backend.router.analyzer import QueryAnalyzer
        low = next(ex for ex in EXAMPLE_QUERIES if ex["complexity"] == "LOW")
        result = QueryAnalyzer().analyze(low["query"])
        assert result.complexity.value == "LOW"

    def test_high_example_is_high_complexity(self):
        from backend.router.analyzer import QueryAnalyzer
        high = next(ex for ex in EXAMPLE_QUERIES if ex["complexity"] == "HIGH")
        result = QueryAnalyzer().analyze(high["query"])
        assert result.complexity.value == "HIGH"

    def test_medium_example_is_medium_complexity(self):
        from backend.router.analyzer import QueryAnalyzer
        med = next(ex for ex in EXAMPLE_QUERIES if ex["complexity"] == "MEDIUM")
        result = QueryAnalyzer().analyze(med["query"])
        assert result.complexity.value == "MEDIUM"
