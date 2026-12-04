"""
Groq LLM Provider – NeuroRoute Phase 5.

Calls the Groq API using the official Groq Python SDK.  Implements the
same ``LLMProvider`` interface as ``MockLLMProvider`` so it can be dropped
in without any other code changes.

Security rules
--------------
* The API key is accepted only via the constructor argument (which comes
  from ``backend.config.Settings``).  It is never read from globals here,
  never logged, and never included in exception messages or tracebacks.
* Error messages describe *what went wrong* (e.g. "authentication failed")
  without echoing any credential value.

Failure handling
----------------
* ``AuthenticationError``  → ``ProviderError`` (bad key — tell operator)
* ``RateLimitError``       → ``ProviderError`` (quota exhausted)
* ``APITimeoutError``      → ``ProviderError`` (request timed out)
* ``NotFoundError``        → ``ProviderError`` (model not available)
* ``APIConnectionError``   → ``ProviderError`` (network unreachable)
* ``APIStatusError``       → ``ProviderError`` (unexpected HTTP status)
* Any other Exception      → ``ProviderError`` (unexpected, logged safely)

The Groq client is configured with the caller-supplied ``timeout`` and
``max_retries`` so the provider never hangs indefinitely.

Health check
------------
``health_check()`` returns the cached result of a one-time initialisation
probe rather than calling the API on every health request.  It is updated
lazily on each ``generate()`` call: a successful call sets it to ``True``,
a fatal auth/config error sets it to ``False``.
"""

import logging
import time
from typing import Optional

import groq

from backend.config import Settings
from backend.providers.base import LLMProvider, ProviderError, ProviderResponse
from backend.schemas import Route

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Route → model-id mapping and per-route limits
# ---------------------------------------------------------------------------

# Configurable completion token limits per route (Phase 6.1).
# Raised for BALANCED / REASONING so complex mathematical derivations and
# structured answers are not cut off mid-sentence.
_MAX_TOKENS: dict[Route, int] = {
    Route.QUICK:     512,
    Route.BALANCED:  1536,
    Route.REASONING: 4096,
}

# Concise system prompt steering models toward well-formatted output.
# Keeps LaTeX inside $...$ / $$...$$ (which Streamlit renders natively),
# keeps derivations out of tables (which otherwise overflow), and asks for
# complete, structured answers rather than padded length.
_SYSTEM_PROMPT = (
    "You are a helpful assistant. Follow these formatting rules exactly:\n"
    "1. Use clean Markdown for structure (headings, lists, bold).\n"
    "2. Write inline mathematics as $x^2 + y^2$ and display equations on "
    "their own lines as $$E = mc^2$$. Never use \\( \\) or \\[ \\].\n"
    "3. Place complex mathematical derivations outside tables, as regular "
    "text or display equations. Keep tables narrow: at most 4 columns and "
    "short cell text.\n"
    "4. Use fenced code blocks (```python ... ```) for any programming "
    "example, with the language tag.\n"
    "5. Prefer complete, structured answers over unnecessarily lengthy "
    "responses. Finish every sentence and section you start."
)

# Hard cap on response text length stored in ProviderResponse.
# If the API returns more characters we truncate and append a note.
_RESPONSE_CHAR_LIMIT = 4000


def _build_model_map(settings: Settings) -> dict[Route, str]:
    return {
        Route.QUICK:     settings.groq_quick_model,
        Route.BALANCED:  settings.groq_balanced_model,
        Route.REASONING: settings.groq_reasoning_model,
    }


# ---------------------------------------------------------------------------
# Provider
# ---------------------------------------------------------------------------


class GroqLLMProvider(LLMProvider):
    """
    Real LLM provider backed by the Groq API.

    Usage::

        from backend.config import settings
        provider = GroqLLMProvider(settings)
        response = provider.generate("Explain backpropagation.", Route.BALANCED)
        # response.is_mock is False
        # response.provider == "groq"
        # response.model_id contains the specific model used
    """

    _PROVIDER_ID = "groq"

    def __init__(self, settings: Settings) -> None:
        """
        Parameters
        ----------
        settings:
            A fully-validated ``Settings`` instance.  ``settings.groq_api_key``
            must be non-empty (enforced by ``load_settings()``).
        """
        self._model_map = _build_model_map(settings)
        self._timeout   = settings.groq_timeout_seconds

        # Build the synchronous Groq client.
        # The key is passed directly — never stored as an instance attribute
        # so it cannot accidentally leak via repr() or logging.
        self._client = groq.Groq(
            api_key     = settings.groq_api_key,
            timeout     = settings.groq_timeout_seconds,
            max_retries = settings.groq_max_retries,
        )

        # Tracks whether the last generate() call succeeded.
        # Initialised to True optimistically; set to False on auth failure.
        self._last_healthy: bool = True

    # ------------------------------------------------------------------
    # LLMProvider interface
    # ------------------------------------------------------------------

    @property
    def provider_id(self) -> str:
        return self._PROVIDER_ID

    def generate(self, query: str, route: Route) -> ProviderResponse:
        """
        Call the Groq chat-completions endpoint and return a response.

        Parameters
        ----------
        query:
            The user's query string.
        route:
            Determines which Groq model to use (QUICK / BALANCED / REASONING).

        Returns
        -------
        ProviderResponse
            Populated with actual token usage and model id from the API.
            ``is_mock`` is always ``False``.

        Raises
        ------
        ProviderError
            On any Groq API error, with a human-readable message that does
            not expose the API key or any sensitive configuration.
        """
        model_id = self._model_map.get(route)
        if model_id is None:
            raise ProviderError(
                f"GroqLLMProvider does not support route '{route.value}'. "
                f"Supported routes: {[r.value for r in self._model_map]}"
            )

        t_start = time.perf_counter()
        try:
            completion = self._client.chat.completions.create(
                model = model_id,
                messages = [
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user",   "content": query},
                ],
                max_tokens = _MAX_TOKENS[route],
            )
            self._last_healthy = True
        except groq.AuthenticationError:
            self._last_healthy = False
            raise ProviderError(
                "Groq authentication failed. Check that GROQ_API_KEY is correct."
            )
        except groq.RateLimitError:
            raise ProviderError(
                "Groq rate limit reached. Reduce request frequency or upgrade your plan."
            )
        except groq.APITimeoutError:
            raise ProviderError(
                f"Groq request timed out after {self._timeout}s."
            )
        except groq.NotFoundError:
            raise ProviderError(
                f"Groq model '{model_id}' was not found. "
                "Check GROQ_QUICK_MODEL / GROQ_BALANCED_MODEL / GROQ_REASONING_MODEL."
            )
        except groq.APIConnectionError:
            raise ProviderError(
                "Could not connect to the Groq API. Check your network connection."
            )
        except groq.APIStatusError as exc:
            raise ProviderError(
                f"Groq API returned an unexpected status ({exc.status_code}). "
                "See application logs for details."
            )
        except Exception as exc:
            # Log the exception type only — not the message, which could
            # contain partial credentials in some edge cases.
            logger.error("Unexpected error from Groq SDK: %s", type(exc).__name__)
            raise ProviderError(
                f"Unexpected error calling Groq API: {type(exc).__name__}"
            )

        t_end = time.perf_counter()
        provider_latency_ms = round((t_end - t_start) * 1000.0, 3)

        # Extract text; truncate overlong responses with a clear note.
        raw_text: str = completion.choices[0].message.content or ""
        if len(raw_text) > _RESPONSE_CHAR_LIMIT:
            response_text = (
                raw_text[:_RESPONSE_CHAR_LIMIT]
                + f"\n\n[Response truncated at {_RESPONSE_CHAR_LIMIT} characters]"
            )
        else:
            response_text = raw_text

        # Extract the provider's finish reason (None-safe).
        # "length" means the completion hit its token limit and was cut off;
        # "stop" means the model finished naturally.
        finish_reason: Optional[str] = getattr(
            completion.choices[0], "finish_reason", None
        )
        is_truncated = finish_reason == "length" or len(raw_text) > _RESPONSE_CHAR_LIMIT

        # Extract token usage — None if the API didn't return it
        usage = completion.usage
        prompt_tokens:     Optional[int] = getattr(usage, "prompt_tokens",     None)
        completion_tokens: Optional[int] = getattr(usage, "completion_tokens", None)
        total_tokens:      Optional[int] = getattr(usage, "total_tokens",      None)

        return ProviderResponse(
            text                = response_text,
            provider            = self._PROVIDER_ID,
            is_mock             = False,
            model_id            = completion.model,
            prompt_tokens       = prompt_tokens,
            completion_tokens   = completion_tokens,
            total_tokens        = total_tokens,
            provider_latency_ms = provider_latency_ms,
            finish_reason       = finish_reason,
            is_truncated        = is_truncated,
        )

    def health_check(self) -> bool:
        """
        Return the cached health state without calling the API.

        ``True``  — the last generate() call succeeded, or no call has been
                    made yet (optimistic default).
        ``False`` — the last generate() call failed with an authentication
                    or configuration error.

        This design avoids consuming API quota on every health poll.
        """
        return self._last_healthy
