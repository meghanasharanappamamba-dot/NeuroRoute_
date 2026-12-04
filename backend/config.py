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

# ML / hybrid classifier defaults
_DEFAULT_CLASSIFIER_MODE  = "hybrid"
_DEFAULT_ML_THRESHOLD     = 0.50
_DEFAULT_ML_ARTIFACT_PATH = ""    # empty = project default (models/complexity_classifier.joblib)

# Quality verification and escalation defaults (Phase 8)
_DEFAULT_QUALITY_THRESHOLD   = 0.70   # score below this triggers escalation
_DEFAULT_ESCALATION_ENABLED  = True
_DEFAULT_MAX_ESCALATIONS     = 1      # max escalation attempts per request

# Persistence and cost (Phase 9)
_DEFAULT_DB_PATH              = "neuroroute.db"
_DEFAULT_COST_TRACKING        = True

# Adaptive routing (Phase 10)
_DEFAULT_ADAPTIVE_ENABLED     = True    # adaptive routing active
_DEFAULT_ADAPTIVE_MIN_SAMPLES = 10      # min comparable observations per candidate
_DEFAULT_ADAPTIVE_WINDOW_DAYS = 30      # historical look-back window
_DEFAULT_ADAPTIVE_BASELINE_MAX_QUALITY = 0.60  # baseline pass rate below this triggers consideration
_DEFAULT_ADAPTIVE_CANDIDATE_MIN_QUALITY = 0.75  # candidate pass rate must meet this
_DEFAULT_ADAPTIVE_CANDIDATE_MARGIN     = 0.10   # candidate must beat baseline by this margin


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

    # Classifier settings (Phase 7C)
    classifier_mode:      str    # "heuristic" | "ml" | "hybrid"
    ml_threshold:         float  # ML accept threshold (0.0–1.0)
    ml_artifact_path:     str    # empty string = use project default

    # Quality verification and escalation settings (Phase 8)
    quality_threshold:    float  # score below this triggers escalation (0.0–1.0)
    escalation_enabled:   bool   # whether automatic escalation is active
    max_escalations:      int    # maximum escalation attempts per request (≥ 0)

    # Persistence and cost tracking (Phase 9)
    db_path:              str    # path to SQLite file
    cost_tracking:        bool   # whether to compute estimated costs

    # Adaptive routing (Phase 10)
    adaptive_enabled:     bool   # whether adaptive routing is active
    adaptive_min_samples: int    # min comparable observations per candidate
    adaptive_window_days: int    # historical look-back window (days)
    adaptive_baseline_max_quality: float  # baseline pass rate must be below this
    adaptive_candidate_min_quality: float # candidate pass rate must be at least this
    adaptive_candidate_margin:     float  # candidate must beat baseline by this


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

    try:
        ml_threshold = float(os.environ.get("ML_THRESHOLD", _DEFAULT_ML_THRESHOLD))
        if not (0.0 <= ml_threshold <= 1.0):
            raise ValueError
    except (ValueError, TypeError):
        raise ValueError(
            "ML_THRESHOLD must be a float in [0.0, 1.0], "
            f"got: {os.environ.get('ML_THRESHOLD')!r}"
        )

    classifier_mode = os.environ.get("CLASSIFIER_MODE", _DEFAULT_CLASSIFIER_MODE).strip().lower()
    if classifier_mode not in ("heuristic", "ml", "hybrid"):
        raise ValueError(
            f"CLASSIFIER_MODE must be 'heuristic', 'ml', or 'hybrid', "
            f"got: {classifier_mode!r}"
        )

    try:
        quality_threshold = float(os.environ.get("QUALITY_THRESHOLD", _DEFAULT_QUALITY_THRESHOLD))
        if not (0.0 <= quality_threshold <= 1.0):
            raise ValueError
    except (ValueError, TypeError):
        raise ValueError(
            "QUALITY_THRESHOLD must be a float in [0.0, 1.0], "
            f"got: {os.environ.get('QUALITY_THRESHOLD')!r}"
        )

    _esc_raw = os.environ.get("ESCALATION_ENABLED", str(_DEFAULT_ESCALATION_ENABLED)).strip().lower()
    if _esc_raw in ("true", "1", "yes"):
        escalation_enabled = True
    elif _esc_raw in ("false", "0", "no"):
        escalation_enabled = False
    else:
        raise ValueError(
            f"ESCALATION_ENABLED must be a boolean (true/false), got: {_esc_raw!r}"
        )

    try:
        max_escalations = int(os.environ.get("MAX_ESCALATIONS", _DEFAULT_MAX_ESCALATIONS))
        if max_escalations < 0:
            raise ValueError
    except (ValueError, TypeError):
        raise ValueError(
            "MAX_ESCALATIONS must be a non-negative integer, "
            f"got: {os.environ.get('MAX_ESCALATIONS')!r}"
        )

    _ct_raw = os.environ.get("COST_TRACKING", str(_DEFAULT_COST_TRACKING)).strip().lower()
    cost_tracking = _ct_raw in ("true", "1", "yes")

    # Phase 10 — adaptive routing
    _ad_raw = os.environ.get("ADAPTIVE_ROUTING_ENABLED", str(_DEFAULT_ADAPTIVE_ENABLED)).strip().lower()
    adaptive_enabled = _ad_raw in ("true", "1", "yes")

    try:
        adaptive_min_samples = int(os.environ.get("ADAPTIVE_MIN_SAMPLES", _DEFAULT_ADAPTIVE_MIN_SAMPLES))
        if adaptive_min_samples < 1:
            raise ValueError
    except (ValueError, TypeError):
        raise ValueError(
            "ADAPTIVE_MIN_SAMPLES must be a positive integer, "
            f"got: {os.environ.get('ADAPTIVE_MIN_SAMPLES')!r}"
        )

    try:
        adaptive_window_days = int(os.environ.get("ADAPTIVE_HISTORY_WINDOW", _DEFAULT_ADAPTIVE_WINDOW_DAYS))
        if adaptive_window_days < 1:
            raise ValueError
    except (ValueError, TypeError):
        raise ValueError(
            "ADAPTIVE_HISTORY_WINDOW must be a positive integer (days), "
            f"got: {os.environ.get('ADAPTIVE_HISTORY_WINDOW')!r}"
        )

    def _adaptive_float(name: str, default: float) -> float:
        try:
            v = float(os.environ.get(name, default))
            if not (0.0 <= v <= 1.0):
                raise ValueError
            return v
        except (ValueError, TypeError):
            raise ValueError(
                f"{name} must be a float in [0.0, 1.0], "
                f"got: {os.environ.get(name)!r}"
            )

    adaptive_baseline_max_quality    = _adaptive_float("ADAPTIVE_BASELINE_MAX_QUALITY",    _DEFAULT_ADAPTIVE_BASELINE_MAX_QUALITY)
    adaptive_candidate_min_quality   = _adaptive_float("ADAPTIVE_CANDIDATE_MIN_QUALITY",  _DEFAULT_ADAPTIVE_CANDIDATE_MIN_QUALITY)
    _margin_raw = os.environ.get("ADAPTIVE_CANDIDATE_MARGIN", _DEFAULT_ADAPTIVE_CANDIDATE_MARGIN)
    try:
        adaptive_candidate_margin = float(_margin_raw)
        if not (0.0 <= adaptive_candidate_margin <= 1.0):
            raise ValueError
    except (ValueError, TypeError):
        raise ValueError(
            f"ADAPTIVE_CANDIDATE_MARGIN must be a float in [0.0, 1.0], got: {_margin_raw!r}"
        )

    return Settings(
        llm_provider          = provider,
        groq_api_key          = groq_api_key,
        groq_quick_model      = os.environ.get("GROQ_QUICK_MODEL",    _DEFAULT_QUICK_MODEL),
        groq_balanced_model   = os.environ.get("GROQ_BALANCED_MODEL", _DEFAULT_BALANCED_MODEL),
        groq_reasoning_model  = os.environ.get("GROQ_REASONING_MODEL", _DEFAULT_REASONING_MODEL),
        groq_timeout_seconds  = timeout,
        groq_max_retries      = max_retries,
        classifier_mode       = classifier_mode,
        ml_threshold          = ml_threshold,
        ml_artifact_path      = os.environ.get("ML_ARTIFACT_PATH", _DEFAULT_ML_ARTIFACT_PATH).strip(),
        quality_threshold     = quality_threshold,
        escalation_enabled    = escalation_enabled,
        max_escalations       = max_escalations,
        db_path               = os.environ.get("DB_PATH", _DEFAULT_DB_PATH).strip() or _DEFAULT_DB_PATH,
        cost_tracking         = cost_tracking,
        adaptive_enabled      = adaptive_enabled,
        adaptive_min_samples  = adaptive_min_samples,
        adaptive_window_days  = adaptive_window_days,
        adaptive_baseline_max_quality    = adaptive_baseline_max_quality,
        adaptive_candidate_min_quality   = adaptive_candidate_min_quality,
        adaptive_candidate_margin        = adaptive_candidate_margin,
    )


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------
# Loaded once at import time.  Tests that need different settings should
# call load_settings() directly after patching os.environ, or replace
# this reference with monkeypatch.

settings: Settings = load_settings()
