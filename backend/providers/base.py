"""
LLM Provider interface – NeuroRoute Phase 4.

Every provider, real or mock, must implement ``LLMProvider``.  The
interface is intentionally minimal so adding a new provider (OpenAI,
Anthropic, local Ollama, …) only requires implementing two methods.

Design rules
------------
* No network calls, credentials or external state belong in this file.
* ``ProviderResponse`` is a plain data class — it carries the text
  produced by the model, the provider name, and an ``is_mock`` flag so
  callers never have to guess whether the content is simulated.
* Phase 5 adds optional extended fields (token usage, model id, latency).
  All are ``None`` for providers that cannot measure them honestly.
  Nothing is fabricated.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

from backend.schemas import Route


@dataclass
class ProviderResponse:
    """
    The result returned by any LLMProvider.

    Core fields (Phase 4)
    ---------------------
    text:
        The model's response text.
    provider:
        Stable identifier of the provider (e.g. ``"mock"``, ``"groq"``).
    is_mock:
        ``True`` when the response is simulated.

    Extended fields (Phase 5 – optional, None when not available)
    -------------------------------------------------------------
    model_id:
        The specific model that produced the response
        (e.g. ``"openai/gpt-oss-20b"``).  ``None`` for mock.
    prompt_tokens:
        Input tokens consumed, as reported by the API.  ``None`` for mock.
    completion_tokens:
        Output tokens generated.  ``None`` for mock.
    total_tokens:
        Sum of prompt + completion tokens.  ``None`` for mock.
    provider_latency_ms:
        Wall-clock time for the provider API call in milliseconds,
        measured with ``time.perf_counter()``.  ``None`` for mock.

    Phase 6.1 additions (optional, None when not available)
    -------------------------------------------------------
    finish_reason:
        Why the model stopped generating, as reported by the API
        (``"stop"`` = natural end, ``"length"`` = token limit hit).
        ``None`` for mock.
    is_truncated:
        ``True`` when the response was cut off (finish_reason == "length"
        or the hard character limit was reached).  ``None`` when unknown;
        ``False`` for the mock provider (its responses are fixed templates
        that are never truncated).
    """
    # Core
    text:     str
    provider: str
    is_mock:  bool

    # Extended – default None; set by real providers only
    model_id:            Optional[str]   = field(default=None)
    prompt_tokens:       Optional[int]   = field(default=None)
    completion_tokens:   Optional[int]   = field(default=None)
    total_tokens:        Optional[int]   = field(default=None)
    provider_latency_ms: Optional[float] = field(default=None)

    # Phase 6.1 – completion completeness
    finish_reason: Optional[str]  = field(default=None)
    is_truncated:  Optional[bool] = field(default=None)


class LLMProvider(ABC):
    """
    Abstract base class for all LLM provider implementations.

    Subclass this and implement ``generate`` and ``health_check`` to
    plug a new provider into the inference pipeline without touching any
    other part of the codebase.

    Example
    -------
    ::

        class OpenAIProvider(LLMProvider):
            @property
            def provider_id(self) -> str:
                return "openai-gpt4o"

            def generate(self, query: str, route: Route) -> ProviderResponse:
                # call OpenAI API here
                ...

            def health_check(self) -> bool:
                # ping the API here
                ...
    """

    @property
    @abstractmethod
    def provider_id(self) -> str:
        """
        A short, stable identifier for this provider.

        Used in ``ProviderResponse.provider`` and in health-check reporting.
        Must be unique across all registered providers.
        """

    @abstractmethod
    def generate(self, query: str, route: Route) -> ProviderResponse:
        """
        Generate a response for *query* on the given *route*.

        Parameters
        ----------
        query:
            The user's original query string.
        route:
            The ``Route`` the routing engine selected.  Providers may use
            this to adjust model choice, prompt template, or generation
            parameters.

        Returns
        -------
        ProviderResponse
            Always returns a ``ProviderResponse``; never raises on a
            recoverable error — return a response with an error message in
            ``text`` and ``is_mock=False`` instead so the pipeline can log
            and surface the failure gracefully.

        Raises
        ------
        ProviderError
            For unrecoverable failures (bad credentials, unsupported route,
            etc.).  The inference service catches this and converts it to an
            HTTP 502.
        """

    @abstractmethod
    def health_check(self) -> bool:
        """
        Return ``True`` if the provider is reachable and operational.

        Must not raise; return ``False`` on any failure.
        """


class ProviderError(Exception):
    """
    Raised by a provider for unrecoverable failures.

    The inference service catches ``ProviderError`` and converts it to an
    HTTP 502 Bad Gateway response so the caller gets a clear error rather
    than a 500 Internal Server Error.
    """
