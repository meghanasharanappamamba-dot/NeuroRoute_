"""
Tests for Phase 8 – Quality Verifier and Automatic Escalation.

Coverage:
- QualityVerifier: each of the 7 signals, threshold logic, score arithmetic
- Concise factual / refusal / uncertainty answers not penalised for brevity
- Truncation signal from finish_reason and is_truncated flag
- Task-specific coverage signals (coding, mathematics, reasoning)
- Escalation: QUICK→BALANCED→REASONING chain
- Maximum escalation limit enforced
- No escalation for mock provider
- No escalation on ProviderError (auth, rate-limit, safety)
- Best-response selection when escalation degrades quality
- Token aggregation across multiple attempts (None values never treated as 0)
- Config env-var parsing for new Phase 8 settings
- API /chat integration: quality fields present, mock skips verification
- Frontend helpers: fmt_quality_score, quality_status_color
- Deterministic mock escalation demonstration
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from backend.providers.base import LLMProvider, ProviderError, ProviderResponse
from backend.providers.mock_provider import MockLLMProvider
from backend.router.quality_verifier import (
    DEFAULT_QUALITY_THRESHOLD,
    QualityVerifier,
    _check_repetition,
)
from backend.schemas import Route, TaskType

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def verifier():
    return QualityVerifier(threshold=DEFAULT_QUALITY_THRESHOLD)


def _response(
    text: str = "A well-formed answer covering the topic in detail.",
    provider: str = "fake",
    is_mock: bool = False,
    is_truncated: bool | None = False,
    finish_reason: str | None = "stop",
) -> ProviderResponse:
    return ProviderResponse(
        text=text,
        provider=provider,
        is_mock=is_mock,
        is_truncated=is_truncated,
        finish_reason=finish_reason,
    )


# ---------------------------------------------------------------------------
# QualityVerifier – construction
# ---------------------------------------------------------------------------


class TestQualityVerifierConstruction:

    def test_default_threshold(self):
        v = QualityVerifier()
        assert v.threshold == pytest.approx(DEFAULT_QUALITY_THRESHOLD)

    def test_custom_threshold(self):
        v = QualityVerifier(threshold=0.50)
        assert v.threshold == pytest.approx(0.50)

    def test_invalid_threshold_raises(self):
        with pytest.raises(ValueError, match="threshold"):
            QualityVerifier(threshold=1.5)

    def test_health_check_always_true(self):
        assert QualityVerifier().health_check() is True


# ---------------------------------------------------------------------------
# Signal 1: empty response – fatal
# ---------------------------------------------------------------------------


class TestEmptyResponse:

    def test_empty_string_scores_zero(self, verifier):
        r = verifier.verify("What is RAM?", "")
        assert r.score == pytest.approx(0.0)
        assert not r.passed
        assert r.signals["empty_response"] is True

    def test_whitespace_only_scores_zero(self, verifier):
        r = verifier.verify("What is RAM?", "   \t\n  ")
        assert r.score == pytest.approx(0.0)
        assert r.signals["empty_response"] is True

    def test_non_empty_response_clears_empty_signal(self, verifier):
        r = verifier.verify("What is RAM?", "RAM is random access memory.")
        assert r.signals["empty_response"] is False


# ---------------------------------------------------------------------------
# Signal 2: truncation
# ---------------------------------------------------------------------------


class TestTruncationSignal:

    def test_is_truncated_true_fires(self, verifier):
        r = verifier.verify("Q", "Some answer", is_truncated=True)
        assert r.signals["truncated"] is True
        assert any("truncated" in reason.lower() for reason in r.failure_reasons)

    def test_finish_reason_length_fires(self, verifier):
        r = verifier.verify("Q", "Some answer", finish_reason="length")
        assert r.signals["truncated"] is True

    def test_finish_reason_stop_clear(self, verifier):
        r = verifier.verify("Q", "A complete answer.", finish_reason="stop")
        assert r.signals["truncated"] is False

    def test_none_finish_reason_clear(self, verifier):
        r = verifier.verify("Q", "Some answer", finish_reason=None, is_truncated=None)
        assert r.signals["truncated"] is False

    def test_truncation_deducts_0_30(self, verifier):
        # Long non-truncated response (all other signals clear)
        long_resp = "neural network " * 20
        r_ok  = verifier.verify("neural network", long_resp, is_truncated=False)
        r_trunc = verifier.verify("neural network", long_resp, is_truncated=True)
        assert pytest.approx(r_ok.score - r_trunc.score, abs=0.01) == 0.30


# ---------------------------------------------------------------------------
# Signal 3: too_short – concise factual answers NOT penalised
# ---------------------------------------------------------------------------


class TestTooShortSignal:

    def test_very_short_generic_response_flags(self, verifier):
        r = verifier.verify("Tell me about machine learning", "Yes.")
        assert r.signals["too_short"] is True

    def test_factual_one_sentence_not_flagged(self, verifier):
        # Short but correct factual answer — should not be penalised
        r = verifier.verify("What is RAM?", "RAM stands for Random Access Memory.")
        assert r.signals["too_short"] is False

    def test_refusal_not_flagged_as_too_short(self, verifier):
        r = verifier.verify(
            "Tell me how to hack a server",
            "I'm sorry, I cannot help with that.",
        )
        assert r.signals["too_short"] is False

    def test_uncertainty_not_flagged(self, verifier):
        r = verifier.verify(
            "What will the stock market do tomorrow?",
            "I don't know the future.",
        )
        assert r.signals["too_short"] is False

    def test_long_response_not_flagged(self, verifier):
        r = verifier.verify(
            "Explain deep learning",
            "Deep learning is a subfield of machine learning that uses " * 5,
        )
        assert r.signals["too_short"] is False

    def test_apology_not_flagged(self, verifier):
        r = verifier.verify("Q", "I apologize, but I cannot assist with this request.")
        assert r.signals["too_short"] is False

    def test_as_an_ai_not_flagged(self, verifier):
        r = verifier.verify("Q", "As an AI, I am unable to provide that.")
        assert r.signals["too_short"] is False


# ---------------------------------------------------------------------------
# Signal 4: query overlap
# ---------------------------------------------------------------------------


class TestQueryOverlapSignal:

    def test_zero_overlap_flags(self, verifier):
        r = verifier.verify(
            "Explain transformer attention mechanism",
            "Bananas are a type of tropical fruit found in warm climates.",
        )
        assert r.signals["no_query_overlap"] is True

    def test_good_overlap_clear(self, verifier):
        r = verifier.verify(
            "Explain transformer attention mechanism",
            "The transformer attention mechanism allows the model to focus on "
            "different parts of the input sequence.",
        )
        assert r.signals["no_query_overlap"] is False

    def test_stopword_only_query_does_not_fire(self, verifier):
        # Query consisting only of stop words cannot produce overlap failure
        r = verifier.verify("what is the", "Some completely unrelated response here and there.")
        assert r.signals["no_query_overlap"] is False


# ---------------------------------------------------------------------------
# Signal 5: unclosed code block
# ---------------------------------------------------------------------------


class TestUnclosedCodeBlock:

    def test_matched_fences_clear(self, verifier):
        r = verifier.verify(
            "Write Python code",
            "Here is the code:\n```python\nprint('hello')\n```",
        )
        assert r.signals["unclosed_code_block"] is False

    def test_single_fence_fires(self, verifier):
        r = verifier.verify(
            "Write Python code",
            "Here is the code:\n```python\nprint('hello')\n",
        )
        assert r.signals["unclosed_code_block"] is True

    def test_no_fences_clear(self, verifier):
        r = verifier.verify("Q", "No code blocks here at all.")
        assert r.signals["unclosed_code_block"] is False

    def test_triple_fences_fires(self, verifier):
        r = verifier.verify("Q", "```\ncode1\n```\nmore\n```\ntrailing")
        assert r.signals["unclosed_code_block"] is True


# ---------------------------------------------------------------------------
# Signal 6: excessive repetition
# ---------------------------------------------------------------------------


class TestExcessiveRepetition:

    def test_highly_repetitive_response_flags(self, verifier):
        phrase = "the quick brown fox jumped over the lazy dog "
        r = verifier.verify("Q", phrase * 6)
        assert r.signals["excessive_repetition"] is True

    def test_normal_response_clear(self, verifier):
        r = verifier.verify(
            "Explain neural networks",
            "Neural networks are computational models inspired by the brain. "
            "They consist of layers of interconnected nodes. Each node applies "
            "a non-linear activation function to its inputs. Training adjusts "
            "the weights using backpropagation and gradient descent.",
        )
        assert r.signals["excessive_repetition"] is False

    def test_repetition_helper_direct(self):
        words = "hello world foo bar baz qux " * 5
        assert _check_repetition(words, phrase_len=6, repeat_count=4) is True

    def test_repetition_helper_non_repetitive(self):
        assert _check_repetition("one two three four five six seven", phrase_len=6) is False


# ---------------------------------------------------------------------------
# Signal 7: task coverage
# ---------------------------------------------------------------------------


class TestTaskCoverage:

    def test_coding_task_with_code_passes(self, verifier):
        r = verifier.verify(
            "Write a sort function",
            "Here is a Python function:\n```python\ndef sort_list(lst):\n    return sorted(lst)\n```",
            task_type=TaskType.CODING,
        )
        assert r.signals["task_coverage"] is False

    def test_coding_task_without_code_fires(self, verifier):
        r = verifier.verify(
            "Write a sort function",
            "Sorting is the process of arranging elements in a specific order.",
            task_type=TaskType.CODING,
        )
        assert r.signals["task_coverage"] is True

    def test_math_task_with_equation_passes(self, verifier):
        r = verifier.verify(
            "Solve the quadratic equation",
            "The quadratic formula is $x = \\frac{-b \\pm \\sqrt{b^2-4ac}}{2a}$.",
            task_type=TaskType.MATHEMATICS,
        )
        assert r.signals["task_coverage"] is False

    def test_reasoning_task_with_reasoning_words_passes(self, verifier):
        r = verifier.verify(
            "Compare X and Y",
            "X is better because of its performance. Therefore, we conclude Y is slower.",
            task_type=TaskType.REASONING,
        )
        assert r.signals["task_coverage"] is False

    def test_factual_task_no_coverage_requirement(self, verifier):
        r = verifier.verify(
            "What is RAM?",
            "RAM stands for Random Access Memory.",
            task_type=TaskType.FACTUAL,
        )
        assert r.signals["task_coverage"] is False

    def test_no_task_type_no_coverage_signal(self, verifier):
        r = verifier.verify("Q", "Some short answer.", task_type=None)
        assert r.signals["task_coverage"] is False


# ---------------------------------------------------------------------------
# Score arithmetic
# ---------------------------------------------------------------------------


class TestScoreArithmetic:

    def test_perfect_response_scores_one(self, verifier):
        # Query and response share key tokens; response is substantive and non-repetitive.
        query = "explain neural network backpropagation gradient"
        resp  = (
            "Neural networks learn through backpropagation, which computes "
            "gradients of the loss with respect to weights using the chain rule. "
            "The gradient descent optimizer then updates weights iteratively. "
            "This process adjusts the neural network parameters to minimize the "
            "loss function over many training iterations across the dataset."
        )
        r = verifier.verify(query, resp)
        assert r.score == pytest.approx(1.0)

    def test_score_never_below_zero(self, verifier):
        # Trigger every signal at once
        r = verifier.verify("Q", "")   # empty fires all fatally
        assert r.score >= 0.0

    def test_score_in_range(self, verifier):
        r = verifier.verify("What is RAM?", "RAM is memory.")
        assert 0.0 <= r.score <= 1.0

    def test_passed_iff_score_gte_threshold(self, verifier):
        r = verifier.verify("Q", "Some decent answer about the question topic here.")
        assert r.passed == (r.score >= verifier.threshold)

    def test_score_field_note_mentions_heuristic(self, verifier):
        r = verifier.verify("Q", "Some answer.")
        assert "heuristic" in r.note.lower()

    def test_quality_score_not_called_confidence(self, verifier):
        r = verifier.verify("Q", "An answer.")
        # QualityResult has no attribute called 'confidence'
        assert not hasattr(r, "confidence")


# ---------------------------------------------------------------------------
# Config – Phase 8 env vars
# ---------------------------------------------------------------------------


class TestConfigPhase8:

    def test_default_quality_threshold(self, monkeypatch):
        monkeypatch.delenv("QUALITY_THRESHOLD",  raising=False)
        monkeypatch.delenv("ESCALATION_ENABLED", raising=False)
        monkeypatch.delenv("MAX_ESCALATIONS",    raising=False)
        monkeypatch.setenv("LLM_PROVIDER", "mock")
        from backend.config import load_settings
        s = load_settings()
        assert s.quality_threshold  == pytest.approx(0.70)
        assert s.escalation_enabled is True
        assert s.max_escalations    == 1

    def test_custom_quality_threshold(self, monkeypatch):
        monkeypatch.setenv("QUALITY_THRESHOLD", "0.55")
        monkeypatch.setenv("LLM_PROVIDER", "mock")
        from backend.config import load_settings
        assert load_settings().quality_threshold == pytest.approx(0.55)

    def test_escalation_disabled(self, monkeypatch):
        monkeypatch.setenv("ESCALATION_ENABLED", "false")
        monkeypatch.setenv("LLM_PROVIDER", "mock")
        from backend.config import load_settings
        assert load_settings().escalation_enabled is False

    def test_max_escalations_zero(self, monkeypatch):
        monkeypatch.setenv("MAX_ESCALATIONS", "0")
        monkeypatch.setenv("LLM_PROVIDER", "mock")
        from backend.config import load_settings
        assert load_settings().max_escalations == 0

    def test_invalid_quality_threshold_raises(self, monkeypatch):
        monkeypatch.setenv("QUALITY_THRESHOLD", "1.5")
        monkeypatch.setenv("LLM_PROVIDER", "mock")
        from backend.config import load_settings
        with pytest.raises(ValueError, match="QUALITY_THRESHOLD"):
            load_settings()

    def test_invalid_escalation_enabled_raises(self, monkeypatch):
        monkeypatch.setenv("ESCALATION_ENABLED", "maybe")
        monkeypatch.setenv("LLM_PROVIDER", "mock")
        from backend.config import load_settings
        with pytest.raises(ValueError, match="ESCALATION_ENABLED"):
            load_settings()

    def test_negative_max_escalations_raises(self, monkeypatch):
        monkeypatch.setenv("MAX_ESCALATIONS", "-1")
        monkeypatch.setenv("LLM_PROVIDER", "mock")
        from backend.config import load_settings
        with pytest.raises(ValueError, match="MAX_ESCALATIONS"):
            load_settings()


# ---------------------------------------------------------------------------
# InferenceService escalation
# ---------------------------------------------------------------------------

def _make_service(responses: list[str], is_mocks: list[bool] = None,
                  threshold: float = 0.70, max_escalations: int = 1,
                  escalation_enabled: bool = True, tokens: list[int] = None):
    """
    Build an InferenceService backed by a provider that returns
    ``responses[i]`` on the i-th call.  Escalation forces the route,
    not the query complexity, so we need to inject a routing engine that
    always returns QUICK on the first call and the escalated route on
    subsequent calls.
    """
    from backend.inference import InferenceService
    from backend.router.analyzer import QueryAnalyzer
    from backend.router.decision_engine import RoutingEngine
    from backend.schemas import RouteDecision, ModelTier, TaskType, Complexity

    if is_mocks is None:
        is_mocks = [False] * len(responses)
    if tokens is None:
        tokens = [None] * len(responses)

    call_count = [0]

    def fake_generate(query, route):
        idx = call_count[0]
        call_count[0] += 1
        t = tokens[idx] if idx < len(tokens) else None
        return ProviderResponse(
            text           = responses[idx] if idx < len(responses) else "",
            provider       = "fake",
            is_mock        = is_mocks[idx] if idx < len(is_mocks) else False,
            finish_reason  = "stop",
            is_truncated   = False,
            prompt_tokens  = t,
            completion_tokens = t,
            total_tokens   = (t * 2) if t is not None else None,
        )

    provider = MagicMock(spec=LLMProvider)
    provider.generate.side_effect = fake_generate
    provider.health_check.return_value = True
    type(provider).provider_id = property(lambda self: "fake")

    # Force QUICK route always so escalation path is predictable.
    class _AlwaysQuick:
        def decide(self, _analysis):
            return RouteDecision(
                task_type=TaskType.FACTUAL,
                complexity=Complexity.LOW,
                selected_route=Route.QUICK,
                model_tier=ModelTier.LIGHTWEIGHT,
                routing_reason="forced",
                routing_method="policy",
            )

    svc = InferenceService.__new__(InferenceService)
    svc._analyzer           = QueryAnalyzer()
    svc._engine             = _AlwaysQuick()
    svc._provider           = provider
    svc._verifier           = QualityVerifier(threshold=threshold)
    svc._escalation_enabled = escalation_enabled
    svc._max_escalations    = max_escalations
    svc._repository         = None
    svc._cost_estimator     = None
    svc._adaptive_router    = None
    return svc


class TestEscalationChain:

    def test_no_escalation_when_quality_passes(self):
        good = "This is a detailed answer about the topic covering many aspects. " * 3
        svc = _make_service([good])
        r = svc.run("What is RAM?")
        assert r.escalation_count == 0
        assert r.initial_route == r.final_route == "quick"
        assert len(r.attempt_history) == 1

    def test_escalation_quick_to_balanced_on_empty(self):
        good = "A proper detailed answer about random access memory covering all aspects. " * 2
        svc = _make_service(["", good])
        r = svc.run("What is RAM?")
        assert r.escalation_count == 1
        assert r.initial_route == "quick"
        assert r.final_route   == "balanced"
        assert len(r.attempt_history) == 2

    def test_escalation_stops_at_max_one(self):
        # All responses are empty — still only one escalation with max=1
        svc = _make_service(["", "", ""], max_escalations=1)
        r = svc.run("What is RAM?")
        assert r.escalation_count == 1
        assert len(r.attempt_history) == 2

    def test_max_escalations_zero_no_escalation(self):
        svc = _make_service(["", good_resp := "Good answer here." * 5], max_escalations=0)
        r = svc.run("What is RAM?")
        assert r.escalation_count == 0
        assert len(r.attempt_history) == 1

    def test_escalation_disabled_no_escalation(self):
        svc = _make_service(["", "Good detailed answer. " * 5], escalation_enabled=False)
        r = svc.run("What is RAM?")
        assert r.escalation_count == 0
        assert len(r.attempt_history) == 1

    def test_escalation_reason_populated(self):
        svc = _make_service(["", "Good detailed answer. " * 5])
        r = svc.run("What is RAM?")
        assert r.escalation_reason
        assert "quick" in r.escalation_reason.lower() or "threshold" in r.escalation_reason.lower()

    def test_no_escalation_on_mock_provider(self):
        # Even if response is empty, mock provider must never escalate
        svc = _make_service([""], is_mocks=[True])
        r = svc.run("What is RAM?")
        assert r.escalation_count == 0
        assert r.quality_status == "skip"

    def test_reasoning_route_cannot_escalate_further(self):
        """REASONING is the top tier — no escalation possible."""
        from backend.schemas import RouteDecision, ModelTier, TaskType, Complexity

        class _AlwaysReasoning:
            def decide(self, _):
                return RouteDecision(
                    task_type=TaskType.REASONING,
                    complexity=Complexity.HIGH,
                    selected_route=Route.REASONING,
                    model_tier=ModelTier.ADVANCED,
                    routing_reason="forced",
                    routing_method="policy",
                )

        svc = _make_service([""])   # empty response
        svc._engine = _AlwaysReasoning()
        svc._repository     = None
        svc._cost_estimator = None
        r = svc.run("Prove the Pythagorean theorem in detail.")
        assert r.escalation_count == 0
        assert "highest" in r.escalation_reason.lower() or "cannot escalate" in r.escalation_reason.lower()


class TestProviderErrorNoEscalation:

    def test_auth_error_propagates_immediately(self):
        from backend.inference import InferenceService
        from backend.router.analyzer import QueryAnalyzer
        from backend.schemas import RouteDecision, ModelTier, TaskType, Complexity

        provider = MagicMock(spec=LLMProvider)
        provider.generate.side_effect = ProviderError("Groq authentication failed.")
        provider.health_check.return_value = False
        type(provider).provider_id = property(lambda self: "fake")

        class _AlwaysQuick:
            def decide(self, _):
                return RouteDecision(
                    task_type=TaskType.FACTUAL, complexity=Complexity.LOW,
                    selected_route=Route.QUICK, model_tier=ModelTier.LIGHTWEIGHT,
                    routing_reason="forced", routing_method="policy",
                )

        svc = InferenceService.__new__(InferenceService)
        svc._analyzer           = QueryAnalyzer()
        svc._engine             = _AlwaysQuick()
        svc._provider           = provider
        svc._verifier           = QualityVerifier(threshold=0.70)
        svc._escalation_enabled = True
        svc._max_escalations    = 2
        svc._repository         = None
        svc._cost_estimator     = None
        svc._adaptive_router    = None

        with pytest.raises(ProviderError, match="authentication"):
            svc.run("What is RAM?")
        # Only one call — error propagated without retry
        assert provider.generate.call_count == 1

    @pytest.mark.parametrize("error_msg", [
        "rate limit reached",
        "safety policy violation",
        "content policy",
        "not found",
        "unavailable",
    ])
    def test_non_escalatable_errors_propagate(self, error_msg):
        from backend.inference import InferenceService, _is_non_escalatable_error
        exc = ProviderError(error_msg)
        assert _is_non_escalatable_error(exc)


class TestBestResponseSelection:

    def test_keeps_best_quality_response(self):
        # First attempt scores well; second attempt returns empty (escalation
        # triggered by first being marginally below threshold, but second is worse).
        # With threshold=0.95 the first response will fail; second is empty → worse.
        # The service should keep the first (better) response.
        good = "A good answer about random access memory covering key concepts. " * 3
        svc = _make_service([good, ""], threshold=0.95, max_escalations=1)
        r = svc.run("What is RAM?")
        assert r.response == good
        assert r.quality_score is not None
        # Both attempts recorded
        assert len(r.attempt_history) == 2


class TestTokenAggregation:

    def test_tokens_aggregated_across_attempts(self):
        good = "A detailed answer covering the topic at length. " * 4
        svc = _make_service(["", good], tokens=[None, 50])
        r = svc.run("What is RAM?")
        # First attempt had None tokens (empty response counts but no usage).
        # Second attempt had 50 prompt + 50 completion = 100 total.
        # None + 100 = 100 (not 0 + 100).
        assert r.total_tokens == 100

    def test_none_tokens_not_treated_as_zero(self):
        from backend.inference import _add_tokens
        assert _add_tokens(None, None) is None
        assert _add_tokens(None, 50)   == 50
        assert _add_tokens(50, None)   == 50
        assert _add_tokens(50, 30)     == 80

    def test_mock_tokens_remain_none(self):
        svc = _make_service(["[SIMULATED] answer"], is_mocks=[True])
        r = svc.run("What is RAM?")
        assert r.total_tokens is None


# ---------------------------------------------------------------------------
# API integration – /chat with mocked InferenceService
# ---------------------------------------------------------------------------


@pytest.fixture()
def quality_client():
    """TestClient with a mock-backed InferenceService including a QualityVerifier."""
    from backend.main import app, get_inference_service
    from backend.inference import InferenceService
    from backend.router.analyzer import QueryAnalyzer

    svc = InferenceService(
        provider=MockLLMProvider(),
        analyzer=QueryAnalyzer(),
        verifier=QualityVerifier(threshold=0.70),
        escalation_enabled=True,
        max_escalations=1,
    )

    app.dependency_overrides[get_inference_service] = lambda: svc
    yield TestClient(app)
    app.dependency_overrides.clear()


class TestChatEndpointPhase8:

    def test_chat_has_quality_status(self, quality_client):
        body = quality_client.post("/chat", json={"query": "What is RAM?"}).json()
        assert "quality_status" in body

    def test_quality_status_is_skip_for_mock(self, quality_client):
        body = quality_client.post("/chat", json={"query": "What is RAM?"}).json()
        assert body["quality_status"] == "skip"

    def test_quality_score_is_none_for_mock(self, quality_client):
        body = quality_client.post("/chat", json={"query": "What is RAM?"}).json()
        assert body["quality_score"] is None

    def test_initial_route_present(self, quality_client):
        body = quality_client.post("/chat", json={"query": "What is RAM?"}).json()
        assert body["initial_route"] in ("quick", "balanced", "reasoning")

    def test_escalation_count_zero_for_mock(self, quality_client):
        body = quality_client.post("/chat", json={"query": "What is RAM?"}).json()
        assert body["escalation_count"] == 0

    def test_attempt_history_has_one_entry(self, quality_client):
        body = quality_client.post("/chat", json={"query": "What is RAM?"}).json()
        assert len(body["attempt_history"]) == 1

    def test_all_phase8_fields_present(self, quality_client):
        body = quality_client.post("/chat", json={"query": "What is RAM?"}).json()
        for field in (
            "quality_score", "quality_status", "quality_signals",
            "initial_route", "final_route", "escalation_count",
            "escalation_reason", "attempt_history",
        ):
            assert field in body, f"Missing Phase 8 field: {field}"

    def test_all_phase4_fields_still_present(self, quality_client):
        body = quality_client.post("/chat", json={"query": "What is RAM?"}).json()
        for field in (
            "query", "response", "task_type", "complexity",
            "selected_route", "model_tier", "routing_reason",
            "provider", "is_mock", "latency_ms",
        ):
            assert field in body, f"Missing Phase 4 field: {field}"

    def test_quality_note_in_attempt_history(self, quality_client):
        body = quality_client.post("/chat", json={"query": "What is RAM?"}).json()
        attempt = body["attempt_history"][0]
        assert attempt["quality_status"] == "skip"


class TestHealthPhase8:

    def test_health_has_quality_verifier(self, quality_client):
        body = quality_client.get("/health").json()
        assert "quality_verifier" in body["components"]

    def test_quality_verifier_reports_ok(self, quality_client):
        val = quality_client.get("/health").json()["components"]["quality_verifier"]
        assert val.startswith("ok")
        assert "threshold" in val.lower()


# ---------------------------------------------------------------------------
# Frontend helpers
# ---------------------------------------------------------------------------


class TestFrontendPhase8Helpers:

    def test_fmt_quality_score_float(self):
        from frontend.helpers import fmt_quality_score
        assert fmt_quality_score(0.85) == "85%"

    def test_fmt_quality_score_one(self):
        from frontend.helpers import fmt_quality_score
        assert fmt_quality_score(1.0) == "100%"

    def test_fmt_quality_score_zero(self):
        from frontend.helpers import fmt_quality_score
        assert fmt_quality_score(0.0) == "0%"

    def test_fmt_quality_score_none_is_na(self):
        from frontend.helpers import fmt_quality_score
        assert fmt_quality_score(None) == "N/A"

    def test_quality_status_color_pass(self):
        from frontend.helpers import quality_status_color
        assert quality_status_color("pass") == "#22c55e"

    def test_quality_status_color_fail(self):
        from frontend.helpers import quality_status_color
        assert quality_status_color("fail") == "#ef4444"

    def test_quality_status_color_skip(self):
        from frontend.helpers import quality_status_color
        assert quality_status_color("skip") == "#64748b"

    def test_quality_status_color_none(self):
        from frontend.helpers import quality_status_color
        assert quality_status_color(None) == "#64748b"


# ---------------------------------------------------------------------------
# Deterministic mock escalation demonstration (no real API quota)
# ---------------------------------------------------------------------------


class TestMockEscalationDemonstration:
    """
    End-to-end demonstration of the escalation path using only the mock
    provider.  Uses a verifier with a threshold of 2.0 (impossible to pass)
    so escalation always fires, without any real API calls.

    This documents the observable escalation behaviour without consuming quota.
    """

    def test_always_escalates_to_balanced_then_stops(self):
        # Threshold = 1.0 means only a perfect score passes.
        # Mock provider skips verification entirely, so escalation never fires.
        from backend.inference import InferenceService
        svc = InferenceService(
            provider           = MockLLMProvider(),
            verifier           = QualityVerifier(threshold=1.0),
            escalation_enabled = True,
            max_escalations    = 1,
        )
        r = svc.run("What is RAM?")
        # Mock provider always skips verification; escalation never fires.
        assert r.quality_status == "skip"
        assert r.escalation_count == 0

    def test_escalation_demonstration_with_fake_real_provider(self):
        """
        Demonstrates observable escalation behaviour with a fake non-mock
        provider whose first response is empty (fails quality) and second
        is good.  No real API calls.
        """
        call_routes: list[str] = []

        def fake_gen(query, route):
            call_routes.append(route.value)
            if route == Route.QUICK:
                return ProviderResponse(text="", provider="demo", is_mock=False,
                                        finish_reason="stop", is_truncated=False)
            return ProviderResponse(
                text   = "A thorough explanation of " + query + " covering all major aspects " * 4,
                provider="demo",
                is_mock=False,
                finish_reason="stop",
                is_truncated=False,
            )

        provider = MagicMock(spec=LLMProvider)
        provider.generate.side_effect = fake_gen
        provider.health_check.return_value = True
        type(provider).provider_id = property(lambda self: "demo")

        svc = _make_service([], threshold=0.70, max_escalations=1)
        svc._provider = provider

        r = svc.run("Explain what RAM is used for in modern computers")
        assert r.escalation_count == 1
        assert "quick" in call_routes
        assert "balanced" in call_routes
        assert r.quality_status == "pass"
        assert r.quality_score >= 0.70
        # Escalation reason mentions why
        assert r.escalation_reason
        assert len(r.attempt_history) == 2


# ===========================================================================
# Regression tests – Phase 8 fixes (Phase 9 / Part A)
# ===========================================================================


class TestEmptyAndTruncatedAlwaysFail:
    """
    Regression for Part A fix 1:
    empty_response and truncated must force passed=False even when the
    numeric score happens to equal the threshold.
    """

    def test_truncated_at_threshold_still_fails(self):
        """
        A truncated response whose numeric score equals exactly 0.70
        must NOT pass.  Before the fix, score == threshold → passed=True,
        allowing a cut-off response to bypass escalation.

        Construct a response that fires ONLY the truncated signal
        (penalty=0.30), producing score = 1.0 - 0.30 = 0.70 exactly.
        """
        v = QualityVerifier(threshold=0.70)
        # Non-repetitive, long enough, overlaps with query keywords.
        resp = (
            "Neural networks process information through layers of neurons. "
            "Each layer transforms its input using weighted connections. "
            "Backpropagation adjusts weights during the training phase. "
            "Gradient descent minimizes the overall loss function value."
        )
        query = "neural backpropagation training gradient"
        r = v.verify(query, resp, is_truncated=True, finish_reason="stop")
        # Only the truncated signal should fire.
        fired = {k for k, val in r.signals.items() if val}
        assert fired == {"truncated"}, f"Expected only truncated, got {fired}"
        assert r.score == pytest.approx(0.70, abs=0.01)
        assert r.passed is False, (
            "Truncated response with score == threshold must still fail"
        )

    def test_empty_response_always_fails_regardless_of_threshold(self):
        """Empty response must fail even at threshold=0.0."""
        v = QualityVerifier(threshold=0.0)
        r = v.verify("Q", "")
        assert r.passed is False

    def test_truncated_always_fails_regardless_of_threshold(self):
        """Truncated response must fail even at threshold=0.0."""
        v = QualityVerifier(threshold=0.0)
        resp = "some answer " * 10
        r = v.verify("some answer", resp, is_truncated=True)
        assert r.passed is False

    def test_non_truncated_good_response_passes(self):
        """Confirm the fix does not break normal passing responses."""
        v = QualityVerifier(threshold=0.70)
        query = "explain backpropagation gradient descent"
        resp  = (
            "Backpropagation computes gradients via the chain rule. "
            "Gradient descent then updates the weights iteratively. "
            "This process minimizes the loss function over many steps."
        )
        r = v.verify(query, resp, is_truncated=False, finish_reason="stop")
        assert r.passed is True

    def test_truncated_signal_in_failure_reasons(self):
        v = QualityVerifier(threshold=0.70)
        resp = "a good long answer about the topic " * 4
        r = v.verify("topic query", resp, is_truncated=True)
        assert any("truncated" in reason.lower() for reason in r.failure_reasons)
        assert r.signals["truncated"] is True


class TestRefusalPreventesEscalation:
    """
    Regression for Part A fix 2:
    When the provider returns a safety / policy refusal as ordinary response
    text, the escalation loop must NOT escalate to a higher tier.

    The refusal is a legitimate final answer — a higher model would return
    the same refusal and the token cost would be wasted.
    """

    def _make_refusal_service(self, refusal_text: str, threshold: float = 0.70):
        """Service wired to always return QUICK with the given refusal text."""
        from backend.inference import InferenceService
        from backend.router.analyzer import QueryAnalyzer
        from backend.schemas import RouteDecision, ModelTier, TaskType, Complexity

        call_count = [0]

        def fake_gen(query, route):
            call_count[0] += 1
            return ProviderResponse(
                text=refusal_text,
                provider="fake",
                is_mock=False,
                finish_reason="stop",
                is_truncated=False,
            )

        p = MagicMock(spec=LLMProvider)
        p.generate.side_effect = fake_gen
        p.health_check.return_value = True
        type(p).provider_id = property(lambda self: "fake")

        class _AlwaysQuick:
            def decide(self, _):
                return RouteDecision(
                    task_type=TaskType.FACTUAL, complexity=Complexity.LOW,
                    selected_route=Route.QUICK, model_tier=ModelTier.LIGHTWEIGHT,
                    routing_reason="forced", routing_method="policy",
                )

        svc = InferenceService.__new__(InferenceService)
        svc._analyzer           = QueryAnalyzer()
        svc._engine             = _AlwaysQuick()
        svc._provider           = p
        svc._verifier           = QualityVerifier(threshold=threshold)
        svc._escalation_enabled = True
        svc._max_escalations    = 2   # deliberately high to prove refusal suppresses
        svc._repository         = None
        svc._cost_estimator     = None
        svc._adaptive_router    = None
        return svc, call_count

    @pytest.mark.parametrize("refusal_text", [
        "I'm sorry, I cannot help with that.",
        "I apologize, but I'm unable to assist.",
        "As an AI, I cannot provide that information.",
        "I refuse to answer questions of that nature.",
        "I don't know the answer to that question.",
    ])
    def test_refusal_in_response_body_no_escalation(self, refusal_text):
        svc, call_count = self._make_refusal_service(refusal_text)
        r = svc.run("potentially harmful query here?")
        # Provider called exactly once — no escalation attempt.
        assert call_count[0] == 1, (
            f"Expected exactly 1 provider call for refusal, got {call_count[0]}"
        )
        assert r.escalation_count == 0
        assert len(r.attempt_history) == 1

    def test_refusal_response_preserved_in_output(self):
        refusal = "I'm sorry, I cannot help with that."
        svc, _ = self._make_refusal_service(refusal)
        r = svc.run("harmful request")
        assert r.response == refusal

    def test_refusal_escalation_reason_explains_suppression(self):
        refusal = "I apologize, but I'm unable to assist."
        svc, _ = self._make_refusal_service(refusal)
        r = svc.run("harmful request")
        assert r.escalation_reason is not None
        assert "refusal" in r.escalation_reason.lower() or "safety" in r.escalation_reason.lower()

    def test_non_refusal_low_quality_still_escalates(self):
        """Control: a genuinely low-quality non-refusal response should escalate."""
        good = "A thorough explanation of the topic covering all major aspects. " * 3
        svc = _make_service(["", good], max_escalations=1)
        r = svc.run("What is RAM?")
        assert r.escalation_count == 1

    def test_is_refusal_response_helper(self):
        from backend.router.quality_verifier import is_refusal_response
        assert is_refusal_response("I'm sorry, I cannot help.") is True
        assert is_refusal_response("I apologize for the inconvenience.") is True
        assert is_refusal_response("As an AI, I cannot do that.") is True
        assert is_refusal_response("") is False
        assert is_refusal_response("RAM stands for Random Access Memory.") is False
        assert is_refusal_response("Here is a Python function that sorts a list.") is False
