"""
Application configuration – NeuroRoute Phase 5.

Reads environment variables (from .env if present, or from the real
environment) and exposes them as a typed, validated ``Settings`` object.

Rules
-----
* python-dotenv loads .env at import time if the file exists.  In
  production or CI the variables come from the real environment instead.
* The .env file is never read in tests — tests set os.environ directly
  or use monkeypatch so they remain self-contained and never depend on a
  developer's local credentials.
* API keys are stored only in the ``Settings`` object and are never
  logged, printed or included in error messages.  Callers that need the
  key access it through ``settings.groq_api_key``; nothing else exposes it.
* If ``LLM_PROVIDER=groq`` is set but ``GROQ_API_KEY`` is missing or
  blank, ``Settings`` raises ``ConfigurationError`` immediately so the
  problem is obvious at startup rather than surfacing as a cryptic auth
  failure mid-request.
"""

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

# Load .env into os.environ (no-op when the file is absent or in CI).
# override=False means real environment variables take precedence over .env.
load_dotenv(override=False)


class ConfigurationError(Exception):
    """
    Raised when required configuration is missing or invalid.

    The message describes *what* is missing without revealing any secret
    values.
    """


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

_DEFAULT_QUICK_MODEL    = "openai/gpt-oss-20b"
_DEFAULT_BALANCED_MODEL = "qwen/qwen3.8-27b"
_DEFAULT_REASONING_MODEL = "openai/gpt-oss-120b"
_DEFAULT_TIMEOUT        = 30      # seconds
_DEFAULT_MAX_RETRIES    = 2


# ---------------------------------------------------------------------------
# Settings dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Settings:
    """
    Immutable, validated application settings.

    Instantiate once at startup via ``load_settings()`` and share the
    instance; never create it inside request handlers.
    """

    # Provider selection: "mock" or "groq"
    llm_provider: str

    # Groq credentials — empty string when provider is not groq
    groq_api_key: str

    # Groq model IDs, one per route
    groq_quick_model:    str
    groq_balanced_model: str
    groq_reasoning_model: str

    # Groq request behaviour
    groq_timeout_seconds: int
    groq_max_retries:     int


def load_settings() -> Settings:
    """
    Read all configuration from the environment and return a ``Settings``.

    Raises
    ------
    ConfigurationError
        If ``LLM_PROVIDER=groq`` is configured but ``GROQ_API_KEY`` is
        absent or blank.
    ValueError
        If ``GROQ_TIMEOUT_SECONDS`` or ``GROQ_MAX_RETRIES`` are set to
        non-integer values.
    """
    provider = os.environ.get("LLM_PROVIDER", "mock").strip().lower()

    groq_api_key = os.environ.get("GROQ_API_KEY", "").strip()

    # Validate eagerly: if Groq is explicitly requested, the key must exist.
    # We never fall back to mock silently — a misconfigured Groq setup should
    # fail loudly so operators notice immediately.
    if provider == "groq" and not groq_api_key:
        raise ConfigurationError(
            "LLM_PROVIDER is set to 'groq' but GROQ_API_KEY is missing or "
            "empty.  Set GROQ_API_KEY in your environment or .env file."
        )

    try:
        timeout = int(os.environ.get("GROQ_TIMEOUT_SECONDS", _DEFAULT_TIMEOUT))
    except ValueError:
        raise ValueError(
            "GROQ_TIMEOUT_SECONDS must be an integer, "
            f"got: {os.environ.get('GROQ_TIMEOUT_SECONDS')!r}"
        )

    try:
        max_retries = int(os.environ.get("GROQ_MAX_RETRIES", _DEFAULT_MAX_RETRIES))
    except ValueError:
        raise ValueError(
            "GROQ_MAX_RETRIES must be an integer, "
            f"got: {os.environ.get('GROQ_MAX_RETRIES')!r}"
        )

    return Settings(
        llm_provider          = provider,
        groq_api_key          = groq_api_key,
        groq_quick_model      = os.environ.get("GROQ_QUICK_MODEL",    _DEFAULT_QUICK_MODEL),
        groq_balanced_model   = os.environ.get("GROQ_BALANCED_MODEL", _DEFAULT_BALANCED_MODEL),
        groq_reasoning_model  = os.environ.get("GROQ_REASONING_MODEL", _DEFAULT_REASONING_MODEL),
        groq_timeout_seconds  = timeout,
        groq_max_retries      = max_retries,
    )


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------
# Loaded once at import time.  Tests that need different settings should
# call load_settings() directly after patching os.environ, or replace
# this reference with monkeypatch.

settings: Settings = load_settings()
