"""
Tests for GroqLLMProvider and backend/config.py – Phase 5.

All Groq SDK calls are patched with unittest.mock so:
- No real API quota is consumed.
- Tests pass regardless of whether a local .env file exists or what it contains.
- Tests are fully deterministic.

Test isolation strategy
-----------------------
Every test that constructs a GroqLLMProvider patches ``groq.Groq`` at the
module level where it is imported (``backend.providers.groq_provider.groq``).
The mock replaces the SDK client so ``generate()`` never touches the network.

``load_settings()`` is tested by patching ``os.environ`` via monkeypatch so
the config module reads controlled values and the real .env is never read.
"""

import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch, PropertyMock

import pytest

import groq as groq_sdk

from backend.config import ConfigurationError, load_settings
from backend.providers.base import ProviderError, ProviderResponse
from backend.providers.groq_provider import GroqLLMProvider
from backend.schemas import Route


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_settings(
    provider: str = "groq",
    api_key: str  = "test-key-not-real",
    quick:   str  = "openai/gpt-oss-20b",
    balanced: str = "qwen/qwen3.8-27b",
    reasoning: str = "openai/gpt-oss-120b",
    timeout: int  = 30,
    retries: int  = 2,
):
    """Return a Settings-like object with controlled values, no real credentials."""
    from backend.config import Settings
    return Settings(
        llm_provider          = provider,
        groq_api_key          = api_key,
        groq_quick_model      = quick,
        groq_balanced_model   = balanced,
        groq_reasoning_model  = reasoning,
        groq_timeout_seconds  = timeout,
        groq_max_retries      = retries,
        classifier_mode       = "hybrid",
        ml_threshold          = 0.50,
        ml_artifact_path      = "",
        quality_threshold     = 0.70,
        escalation_enabled    = True,
        max_escalations       = 1,
        db_path               = "neuroroute_test.db",
        cost_tracking         = False,
        adaptive_enabled      = True,
        adaptive_min_samples  = 10,
        adaptive_window_days  = 30,
        adaptive_baseline_max_quality    = 0.60,
        adaptive_candidate_min_quality   = 0.75,
        adaptive_candidate_margin        = 0.10,
    )


def _make_completion(
    text: str            = "Hello from Groq",
    model: str           = "openai/gpt-oss-20b",
    prompt_tokens: int   = 10,
    completion_tokens: int = 20,
    total_tokens: int    = 30,
    finish_reason: str   = "stop",
):
    """Build a minimal fake Groq ChatCompletion response object."""
    usage = SimpleNamespace(
        prompt_tokens     = prompt_tokens,
        completion_tokens = completion_tokens,
        total_tokens      = total_tokens,
    )
    message = SimpleNamespace(content=text)
    choice  = SimpleNamespace(message=message, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice], model=model, usage=usage)


def _make_provider(settings=None, mock_client=None):
    """
    Construct a GroqLLMProvider with the Groq SDK client patched out.
    Returns (provider, mock_client).
    """
    if settings is None:
        settings = _make_settings()
    if mock_client is None:
        mock_client = MagicMock()

    with patch("backend.providers.groq_provider.groq.Groq", return_value=mock_client):
        provider = GroqLLMProvider(settings)
    return provider, mock_client


# ===========================================================================
# backend/config.py – load_settings()
# ===========================================================================


class TestLoadSettings:

    def test_defaults_to_mock_when_provider_unset(self, monkeypatch):
        monkeypatch.delenv("LLM_PROVIDER", raising=False)
        monkeypatch.delenv("GROQ_API_KEY",  raising=False)
        s = load_settings()
        assert s.llm_provider == "mock"

    def test_accepts_mock_provider_without_api_key(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "mock")
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        s = load_settings()
        assert s.llm_provider == "mock"
        assert s.groq_api_key == ""

    def test_groq_provider_with_key_succeeds(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "groq")
        monkeypatch.setenv("GROQ_API_KEY",  "sk-test-valid")
        s = load_settings()
        assert s.llm_provider == "groq"
        assert s.groq_api_key == "sk-test-valid"

    def test_groq_provider_without_key_raises(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "groq")
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        with pytest.raises(ConfigurationError, match="GROQ_API_KEY"):
            load_settings()

    def test_groq_provider_with_blank_key_raises(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "groq")
        monkeypatch.setenv("GROQ_API_KEY",  "   ")
        with pytest.raises(ConfigurationError, match="GROQ_API_KEY"):
            load_settings()

    def test_default_model_ids_are_set(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "mock")
        monkeypatch.delenv("GROQ_API_KEY",         raising=False)
        monkeypatch.delenv("GROQ_QUICK_MODEL",     raising=False)
        monkeypatch.delenv("GROQ_BALANCED_MODEL",  raising=False)
        monkeypatch.delenv("GROQ_REASONING_MODEL", raising=False)
        s = load_settings()
        assert s.groq_quick_model     == "openai/gpt-oss-20b"
        assert s.groq_balanced_model  == "qwen/qwen3.8-27b"
        assert s.groq_reasoning_model == "openai/gpt-oss-120b"

    def test_custom_model_ids_are_read(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER",          "mock")
        monkeypatch.setenv("GROQ_QUICK_MODEL",      "my-quick")
        monkeypatch.setenv("GROQ_BALANCED_MODEL",   "my-balanced")
        monkeypatch.setenv("GROQ_REASONING_MODEL",  "my-reasoning")
        s = load_settings()
        assert s.groq_quick_model     == "my-quick"
        assert s.groq_balanced_model  == "my-balanced"
        assert s.groq_reasoning_model == "my-reasoning"

    def test_default_timeout_and_retries(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "mock")
        monkeypatch.delenv("GROQ_TIMEOUT_SECONDS", raising=False)
        monkeypatch.delenv("GROQ_MAX_RETRIES",     raising=False)
        s = load_settings()
        assert s.groq_timeout_seconds == 30
        assert s.groq_max_retries     == 2

    def test_custom_timeout_and_retries(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER",         "mock")
        monkeypatch.setenv("GROQ_TIMEOUT_SECONDS", "60")
        monkeypatch.setenv("GROQ_MAX_RETRIES",     "5")
        s = load_settings()
        assert s.groq_timeout_seconds == 60
        assert s.groq_max_retries     == 5

    def test_non_integer_timeout_raises(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER",         "mock")
        monkeypatch.setenv("GROQ_TIMEOUT_SECONDS", "fast")
        with pytest.raises(ValueError, match="GROQ_TIMEOUT_SECONDS"):
            load_settings()

    def test_non_integer_retries_raises(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER",     "mock")
        monkeypatch.setenv("GROQ_MAX_RETRIES", "many")
        with pytest.raises(ValueError, match="GROQ_MAX_RETRIES"):
            load_settings()


# ===========================================================================
# GroqLLMProvider – construction
# ===========================================================================


class TestGroqProviderConstruction:

    def test_provider_id_is_groq(self):
        provider, _ = _make_provider()
        assert provider.provider_id == "groq"

    def test_health_check_true_on_init(self):
        provider, _ = _make_provider()
        assert provider.health_check() is True

    def test_model_map_matches_settings(self):
        s = _make_settings(quick="q", balanced="b", reasoning="r")
        provider, _ = _make_provider(settings=s)
        assert provider._model_map[Route.QUICK]     == "q"
        assert provider._model_map[Route.BALANCED]  == "b"
        assert provider._model_map[Route.REASONING] == "r"

    def test_groq_client_constructed_with_key(self):
        s = _make_settings(api_key="sk-secret")
        with patch("backend.providers.groq_provider.groq.Groq") as mock_cls:
            mock_cls.return_value = MagicMock()
            GroqLLMProvider(s)
        call_kwargs = mock_cls.call_args.kwargs
        assert call_kwargs["api_key"] == "sk-secret"

    def test_groq_client_constructed_with_timeout(self):
        s = _make_settings(timeout=45)
        with patch("backend.providers.groq_provider.groq.Groq") as mock_cls:
            mock_cls.return_value = MagicMock()
            GroqLLMProvider(s)
        assert mock_cls.call_args.kwargs["timeout"] == 45

    def test_groq_client_constructed_with_max_retries(self):
        s = _make_settings(retries=3)
        with patch("backend.providers.groq_provider.groq.Groq") as mock_cls:
            mock_cls.return_value = MagicMock()
            GroqLLMProvider(s)
        assert mock_cls.call_args.kwargs["max_retries"] == 3


# ===========================================================================
# GroqLLMProvider – successful generate() calls
# ===========================================================================


class TestGroqProviderGenerateSuccess:

    def setup_method(self):
        self.mock_client = MagicMock()
        self.provider, _ = _make_provider(mock_client=self.mock_client)

    def _set_response(self, **kwargs):
        completion = _make_completion(**kwargs)
        self.mock_client.chat.completions.create.return_value = completion

    def test_returns_provider_response(self):
        self._set_response()
        resp = self.provider.generate("What is RAM?", Route.QUICK)
        assert isinstance(resp, ProviderResponse)

    def test_is_mock_is_false(self):
        self._set_response()
        resp = self.provider.generate("What is RAM?", Route.QUICK)
        assert resp.is_mock is False

    def test_provider_field_is_groq(self):
        self._set_response()
        resp = self.provider.generate("What is RAM?", Route.QUICK)
        assert resp.provider == "groq"

    def test_response_text_matches_completion(self):
        self._set_response(text="Groq says hello")
        resp = self.provider.generate("test", Route.QUICK)
        assert resp.text == "Groq says hello"

    def test_model_id_matches_completion_model(self):
        self._set_response(model="openai/gpt-oss-20b")
        resp = self.provider.generate("test", Route.QUICK)
        assert resp.model_id == "openai/gpt-oss-20b"

    def test_token_usage_populated(self):
        self._set_response(prompt_tokens=5, completion_tokens=15, total_tokens=20)
        resp = self.provider.generate("test", Route.QUICK)
        assert resp.prompt_tokens     == 5
        assert resp.completion_tokens == 15
        assert resp.total_tokens      == 20

    def test_provider_latency_ms_is_non_negative(self):
        self._set_response()
        resp = self.provider.generate("test", Route.QUICK)
        assert resp.provider_latency_ms is not None
        assert resp.provider_latency_ms >= 0.0

    def test_provider_latency_ms_is_finite(self):
        import math
        self._set_response()
        resp = self.provider.generate("test", Route.QUICK)
        assert math.isfinite(resp.provider_latency_ms)

    def test_quick_route_uses_quick_model(self):
        self._set_response()
        self.provider.generate("test", Route.QUICK)
        call_kwargs = self.mock_client.chat.completions.create.call_args.kwargs
        assert call_kwargs["model"] == "openai/gpt-oss-20b"

    def test_balanced_route_uses_balanced_model(self):
        self._set_response()
        self.provider.generate("test", Route.BALANCED)
        call_kwargs = self.mock_client.chat.completions.create.call_args.kwargs
        assert call_kwargs["model"] == "qwen/qwen3.8-27b"

    def test_reasoning_route_uses_reasoning_model(self):
        self._set_response()
        self.provider.generate("test", Route.REASONING)
        call_kwargs = self.mock_client.chat.completions.create.call_args.kwargs
        assert call_kwargs["model"] == "openai/gpt-oss-120b"

    def test_query_sent_as_user_message(self):
        self._set_response()
        self.provider.generate("my query", Route.QUICK)
        call_kwargs = self.mock_client.chat.completions.create.call_args.kwargs
        messages = call_kwargs["messages"]
        assert any(m["role"] == "user" and m["content"] == "my query" for m in messages)

    def test_health_check_true_after_success(self):
        self._set_response()
        self.provider.generate("test", Route.QUICK)
        assert self.provider.health_check() is True


# ===========================================================================
# GroqLLMProvider – unsupported routes
# ===========================================================================


class TestGroqProviderUnsupportedRoutes:

    def setup_method(self):
        self.provider, _ = _make_provider()

    def test_code_route_raises_provider_error(self):
        with pytest.raises(ProviderError):
            self.provider.generate("Write a sort.", Route.CODE)

    def test_rag_route_raises_provider_error(self):
        with pytest.raises(ProviderError):
            self.provider.generate("Retrieve docs.", Route.RAG)

    def test_error_message_names_route(self):
        with pytest.raises(ProviderError, match="code"):
            self.provider.generate("test", Route.CODE)


# ===========================================================================
# GroqLLMProvider – error handling
# ===========================================================================


class TestGroqProviderErrorHandling:

    def setup_method(self):
        self.mock_client = MagicMock()
        self.provider, _ = _make_provider(mock_client=self.mock_client)

    def _raise(self, exc):
        self.mock_client.chat.completions.create.side_effect = exc

    def test_authentication_error_raises_provider_error(self):
        self._raise(groq_sdk.AuthenticationError(
            message="bad key", response=MagicMock(), body={}
        ))
        with pytest.raises(ProviderError, match="authentication"):
            self.provider.generate("test", Route.QUICK)

    def test_authentication_error_sets_unhealthy(self):
        self._raise(groq_sdk.AuthenticationError(
            message="bad key", response=MagicMock(), body={}
        ))
        try:
            self.provider.generate("test", Route.QUICK)
        except ProviderError:
            pass
        assert self.provider.health_check() is False

    def test_rate_limit_error_raises_provider_error(self):
        self._raise(groq_sdk.RateLimitError(
            message="rate limit", response=MagicMock(), body={}
        ))
        with pytest.raises(ProviderError, match="rate limit"):
            self.provider.generate("test", Route.QUICK)

    def test_timeout_error_raises_provider_error(self):
        self._raise(groq_sdk.APITimeoutError(request=MagicMock()))
        with pytest.raises(ProviderError, match="timed out"):
            self.provider.generate("test", Route.QUICK)

    def test_not_found_error_raises_provider_error(self):
        self._raise(groq_sdk.NotFoundError(
            message="not found", response=MagicMock(), body={}
        ))
        with pytest.raises(ProviderError, match="not found"):
            self.provider.generate("test", Route.QUICK)

    def test_connection_error_raises_provider_error(self):
        self._raise(groq_sdk.APIConnectionError(request=MagicMock()))
        with pytest.raises(ProviderError, match="[Cc]onnect"):
            self.provider.generate("test", Route.QUICK)

    def test_api_status_error_raises_provider_error(self):
        mock_resp = MagicMock()
        mock_resp.status_code = 500
        self._raise(groq_sdk.InternalServerError(
            message="server error", response=mock_resp, body={}
        ))
        with pytest.raises(ProviderError):
            self.provider.generate("test", Route.QUICK)

    def test_unexpected_exception_raises_provider_error(self):
        self._raise(RuntimeError("something unexpected"))
        with pytest.raises(ProviderError):
            self.provider.generate("test", Route.QUICK)

    def test_provider_error_does_not_expose_api_key(self):
        """The API key must never appear in a ProviderError message."""
        api_key = "sk-super-secret-key-12345"
        s = _make_settings(api_key=api_key)
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = groq_sdk.AuthenticationError(
            message="bad key", response=MagicMock(), body={}
        )
        with patch("backend.providers.groq_provider.groq.Groq", return_value=mock_client):
            provider = GroqLLMProvider(s)
        try:
            provider.generate("test", Route.QUICK)
        except ProviderError as exc:
            assert api_key not in str(exc), "API key must not appear in ProviderError"

    def test_rate_limit_does_not_set_unhealthy(self):
        """Rate limit is transient; should not permanently mark provider unhealthy."""
        self._raise(groq_sdk.RateLimitError(
            message="rate limit", response=MagicMock(), body={}
        ))
        try:
            self.provider.generate("test", Route.QUICK)
        except ProviderError:
            pass
        # _last_healthy stays True — rate limits are transient
        assert self.provider.health_check() is True


# ===========================================================================
# GroqLLMProvider – health check
# ===========================================================================


class TestGroqProviderHealthCheck:

    def test_health_check_true_initially(self):
        provider, _ = _make_provider()
        assert provider.health_check() is True

    def test_health_check_does_not_call_api(self):
        provider, mock_client = _make_provider()
        provider.health_check()
        mock_client.chat.completions.create.assert_not_called()

    def test_health_check_true_after_successful_generate(self):
        provider, mock_client = _make_provider()
        mock_client.chat.completions.create.return_value = _make_completion()
        provider.generate("test", Route.QUICK)
        assert provider.health_check() is True

    def test_health_check_false_after_auth_error(self):
        provider, mock_client = _make_provider()
        mock_client.chat.completions.create.side_effect = groq_sdk.AuthenticationError(
            message="bad key", response=MagicMock(), body={}
        )
        try:
            provider.generate("test", Route.QUICK)
        except ProviderError:
            pass
        assert provider.health_check() is False


# ===========================================================================
# GroqLLMProvider – usage fields None-safety
# ===========================================================================


class TestGroqProviderUsageFieldsSafety:
    """usage object may be None or missing fields; must not raise."""

    def test_none_usage_returns_none_tokens(self):
        mock_client = MagicMock()
        provider, _ = _make_provider(mock_client=mock_client)
        completion = _make_completion()
        completion.usage = None
        mock_client.chat.completions.create.return_value = completion
        resp = provider.generate("test", Route.QUICK)
        assert resp.prompt_tokens     is None
        assert resp.completion_tokens is None
        assert resp.total_tokens      is None

    def test_partial_usage_returns_available_fields(self):
        mock_client = MagicMock()
        provider, _ = _make_provider(mock_client=mock_client)
        usage = SimpleNamespace(prompt_tokens=5)   # missing completion_tokens
        completion = _make_completion()
        completion.usage = usage
        mock_client.chat.completions.create.return_value = completion
        resp = provider.generate("test", Route.QUICK)
        assert resp.prompt_tokens     == 5
        assert resp.completion_tokens is None


# ===========================================================================
# _build_provider() factory in main.py
# ===========================================================================


class TestBuildProviderFactory:

    def test_mock_provider_selected_by_default(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "mock")
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        from backend.main import _build_provider
        from backend.providers.mock_provider import MockLLMProvider
        p = _build_provider()
        assert isinstance(p, MockLLMProvider)

    def test_groq_provider_selected_when_configured(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "groq")
        monkeypatch.setenv("GROQ_API_KEY",  "sk-test")
        from backend.main import _build_provider
        from backend.providers.groq_provider import GroqLLMProvider
        with patch("backend.providers.groq_provider.groq.Groq", return_value=MagicMock()):
            p = _build_provider()
        assert isinstance(p, GroqLLMProvider)

    def test_unknown_provider_raises_configuration_error(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "openai")
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        from backend.main import _build_provider
        with pytest.raises(ConfigurationError, match="openai"):
            _build_provider()

    def test_groq_without_key_raises_configuration_error(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "groq")
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        from backend.main import _build_provider
        with pytest.raises(ConfigurationError):
            _build_provider()


# ===========================================================================
# GroqLLMProvider – per-route completion token limits
# ===========================================================================


class TestGroqProviderMaxTokens:
    """The Groq API call must pass the per-route max_tokens limit (Phase 6.1)."""

    _EXPECTED = {Route.QUICK: 512, Route.BALANCED: 1536, Route.REASONING: 4096}

    def setup_method(self):
        self.mock_client = MagicMock()
        self.mock_client.chat.completions.create.return_value = _make_completion()
        self.provider, _ = _make_provider(mock_client=self.mock_client)

    def test_quick_limit_is_512(self):
        self.provider.generate("test", Route.QUICK)
        kwargs = self.mock_client.chat.completions.create.call_args.kwargs
        assert kwargs["max_tokens"] == 512

    def test_balanced_limit_is_1536(self):
        self.provider.generate("test", Route.BALANCED)
        kwargs = self.mock_client.chat.completions.create.call_args.kwargs
        assert kwargs["max_tokens"] == 1536

    def test_reasoning_limit_is_4096(self):
        self.provider.generate("test", Route.REASONING)
        kwargs = self.mock_client.chat.completions.create.call_args.kwargs
        assert kwargs["max_tokens"] == 4096

    def test_all_limits_match_expected_table(self):
        from backend.providers.groq_provider import _MAX_TOKENS
        for route, expected in self._EXPECTED.items():
            assert _MAX_TOKENS[route] == expected


# ===========================================================================
# GroqLLMProvider – system prompt (Phase 6.1)
# ===========================================================================


class TestGroqProviderSystemPrompt:
    """Every request must include the formatting system prompt."""

    def setup_method(self):
        self.mock_client = MagicMock()
        self.mock_client.chat.completions.create.return_value = _make_completion()
        self.provider, _ = _make_provider(mock_client=self.mock_client)

    def test_system_message_present(self):
        self.provider.generate("test", Route.QUICK)
        messages = self.mock_client.chat.completions.create.call_args.kwargs["messages"]
        system = [m for m in messages if m["role"] == "system"]
        assert len(system) == 1

    def test_system_message_first(self):
        self.provider.generate("test", Route.QUICK)
        messages = self.mock_client.chat.completions.create.call_args.kwargs["messages"]
        assert messages[0]["role"] == "system"

    def test_user_message_still_present(self):
        self.provider.generate("my question", Route.QUICK)
        messages = self.mock_client.chat.completions.create.call_args.kwargs["messages"]
        user = [m for m in messages if m["role"] == "user"]
        assert len(user) == 1
        assert user[0]["content"] == "my question"

    def test_system_prompt_mentions_inline_math(self):
        from backend.providers.groq_provider import _SYSTEM_PROMPT
        assert "$" in _SYSTEM_PROMPT

    def test_system_prompt_mentions_code_blocks(self):
        from backend.providers.groq_provider import _SYSTEM_PROMPT
        assert "code block" in _SYSTEM_PROMPT.lower()

    def test_system_prompt_mentions_tables(self):
        from backend.providers.groq_provider import _SYSTEM_PROMPT
        assert "table" in _SYSTEM_PROMPT.lower()


# ===========================================================================
# GroqLLMProvider – finish_reason and truncation (Phase 6.1)
# ===========================================================================


class TestGroqProviderFinishReason:
    """finish_reason and is_truncated must reflect the provider's report."""

    def setup_method(self):
        self.mock_client = MagicMock()
        self.provider, _ = _make_provider(mock_client=self.mock_client)

    def _set_completion(self, **kwargs):
        self.mock_client.chat.completions.create.return_value = _make_completion(**kwargs)

    def test_finish_reason_captured_stop(self):
        self._set_completion(finish_reason="stop")
        resp = self.provider.generate("test", Route.QUICK)
        assert resp.finish_reason == "stop"
        assert resp.is_truncated is False

    def test_finish_reason_captured_length(self):
        self._set_completion(finish_reason="length")
        resp = self.provider.generate("test", Route.QUICK)
        assert resp.finish_reason == "length"
        assert resp.is_truncated is True

    def test_missing_finish_reason_is_none(self):
        completion = _make_completion()
        # Remove the attribute entirely
        del completion.choices[0].finish_reason
        self.mock_client.chat.completions.create.return_value = completion
        resp = self.provider.generate("test", Route.QUICK)
        assert resp.finish_reason is None
        assert resp.is_truncated is False

    def test_char_limit_truncation_also_sets_is_truncated(self):
        # finish_reason is "stop" but the text exceeds the hard char limit
        self._set_completion(text="x" * 5000, finish_reason="stop")
        resp = self.provider.generate("test", Route.QUICK)
        assert resp.is_truncated is True
        assert "[Response truncated at 4000 characters]" in resp.text

    def test_mock_provider_is_never_truncated(self):
        from backend.providers.mock_provider import MockLLMProvider
        resp = MockLLMProvider().generate("test", Route.QUICK)
        assert resp.is_truncated is False

    def test_is_truncated_flows_through_inference_service(self):
        """ChatResponse.is_truncated must mirror the provider's flag."""
        from backend.inference import InferenceService

        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _make_completion(
            finish_reason="length"
        )
        provider, _ = _make_provider(mock_client=mock_client)
        service = InferenceService(provider=provider)
        result = service.run("What is RAM?")
        assert result.is_truncated is True

    def test_is_truncated_false_flows_through_inference_service(self):
        from backend.inference import InferenceService

        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _make_completion(
            finish_reason="stop"
        )
        provider, _ = _make_provider(mock_client=mock_client)
        service = InferenceService(provider=provider)
        result = service.run("What is RAM?")
        assert result.is_truncated is False


# ===========================================================================
# GroqLLMProvider – response truncation
# ===========================================================================


class TestGroqProviderResponseTruncation:
    """Overlong responses must be truncated with a clear note."""

    def setup_method(self):
        self.mock_client = MagicMock()
        self.provider, _ = _make_provider(mock_client=self.mock_client)

    def _set_text(self, text: str):
        self.mock_client.chat.completions.create.return_value = _make_completion(text=text)

    def test_short_response_not_truncated(self):
        self._set_text("A short answer.")
        resp = self.provider.generate("test", Route.QUICK)
        assert resp.text == "A short answer."
        assert "truncated" not in resp.text

    def test_long_response_is_truncated(self):
        self._set_text("x" * 5000)   # exceeds the 4000-char limit
        resp = self.provider.generate("test", Route.QUICK)
        assert len(resp.text) < 5000
        assert "[Response truncated at 4000 characters]" in resp.text

    def test_truncated_response_length_is_bounded(self):
        from backend.providers.groq_provider import _RESPONSE_CHAR_LIMIT
        self._set_text("y" * 9000)
        resp = self.provider.generate("test", Route.QUICK)
        # Bounded to the limit plus the truncation note
        assert len(resp.text) <= _RESPONSE_CHAR_LIMIT + 100

    def test_boundary_length_response_not_truncated(self):
        from backend.providers.groq_provider import _RESPONSE_CHAR_LIMIT
        self._set_text("z" * _RESPONSE_CHAR_LIMIT)   # exactly at the limit
        resp = self.provider.generate("test", Route.QUICK)
        assert "truncated" not in resp.text
        assert len(resp.text) == _RESPONSE_CHAR_LIMIT
