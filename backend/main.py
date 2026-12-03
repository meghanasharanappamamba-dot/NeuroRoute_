"""
NeuroRoute – FastAPI application.

Phase 1: GET /  GET /health
Phase 2: POST /analyze  (heuristic query analyzer)
Phase 3: POST /route    (routing decision engine)
Phase 4: POST /chat     (mock inference pipeline)
Phase 5: provider selection via LLM_PROVIDER env var (mock | groq)
"""

import logging
from datetime import datetime, timezone

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel

from backend.config import ConfigurationError, load_settings
from backend.inference import InferenceService
from backend.providers.base import LLMProvider, ProviderError
from backend.providers.mock_provider import MockLLMProvider
from backend.router.analyzer import QueryAnalyzer
from backend.router.decision_engine import RoutingEngine
from backend.schemas import AnalyzeRequest, AnalyzeResponse, ChatResponse, RouteDecision

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="NeuroRoute",
    description="Self-Optimizing AI Inference Architecture",
    version="0.1.0",
)

APP_VERSION = app.version


# ---------------------------------------------------------------------------
# Provider factory
# ---------------------------------------------------------------------------

def _build_provider() -> LLMProvider:
    """
    Construct the active LLM provider from configuration.

    Rules
    -----
    * ``LLM_PROVIDER=mock`` (or unset) → ``MockLLMProvider``.
    * ``LLM_PROVIDER=groq``            → ``GroqLLMProvider``.
    * Any other value                  → ``ConfigurationError`` at startup.
    * ``LLM_PROVIDER=groq`` without a key → ``ConfigurationError`` from
      ``load_settings()``; never silently falls back to mock.
    """
    settings = load_settings()

    if settings.llm_provider == "mock":
        logger.info("Provider: mock (no API calls will be made)")
        return MockLLMProvider()

    if settings.llm_provider == "groq":
        from backend.providers.groq_provider import GroqLLMProvider
        logger.info("Provider: groq")
        return GroqLLMProvider(settings)

    raise ConfigurationError(
        f"Unknown LLM_PROVIDER value '{settings.llm_provider}'. "
        "Valid options: 'mock', 'groq'."
    )


# ---------------------------------------------------------------------------
# Shared instances
# ---------------------------------------------------------------------------

_analyzer  = QueryAnalyzer()
_engine    = RoutingEngine()
_provider  = _build_provider()
_inference = InferenceService(provider=_provider)


# ---------------------------------------------------------------------------
# Dependency
# ---------------------------------------------------------------------------

def get_inference_service() -> InferenceService:
    """
    FastAPI dependency that returns the active InferenceService.

    Tests override this via ``app.dependency_overrides[get_inference_service]``
    to inject a mock-backed service without touching module-level state or
    reading the .env file.
    """
    return _inference


# ---------------------------------------------------------------------------
# Health-check models
# ---------------------------------------------------------------------------


class WelcomeResponse(BaseModel):
    message: str
    version: str
    docs: str


class ComponentStatus(BaseModel):
    # "ok" or "ok (<provider_id>)" = operational
    # "error"           = component failed health check
    # "not_implemented" = stub not yet built
    query_analyzer:    str
    routing_engine:    str
    inference_service: str
    provider_registry: str
    cost_tracker:      str


class HealthResponse(BaseModel):
    status: str      # "ok" | "degraded"
    version: str
    timestamp: str   # ISO-8601 UTC with millisecond precision
    components: ComponentStatus


# ---------------------------------------------------------------------------
# Health helpers
# ---------------------------------------------------------------------------


def _probe(component, name: str) -> str:
    """Call ``component.health_check()`` and return ``"ok"`` or ``"error"``."""
    try:
        return "ok" if component.health_check() else "error"
    except Exception:
        return "error"


def _check_components() -> ComponentStatus:
    """
    Probe each subsystem.

    inference_service reports ``"ok (<provider_id>)"`` when healthy so
    operators can see which provider is active at a glance.
    Does NOT make external API calls — GroqLLMProvider.health_check()
    returns its cached ``_last_healthy`` flag.
    """
    inference_ok = _probe(_inference, "inference_service")
    if inference_ok == "ok":
        inference_ok = f"ok ({_provider.provider_id})"

    return ComponentStatus(
        query_analyzer    = _probe(_analyzer, "query_analyzer"),
        routing_engine    = _probe(_engine,   "routing_engine"),
        inference_service = inference_ok,
        provider_registry = "not_implemented",
        cost_tracker      = "not_implemented",
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/", response_model=WelcomeResponse, summary="Welcome")
def root() -> WelcomeResponse:
    """Return a brief welcome message and a pointer to the interactive docs."""
    return WelcomeResponse(
        message="Welcome to NeuroRoute – Self-Optimizing AI Inference Architecture",
        version=APP_VERSION,
        docs="/docs",
    )


@app.get("/health", response_model=HealthResponse, summary="Health check")
def health() -> HealthResponse:
    """
    Report service health and each subsystem's status.

    ``status`` is ``"ok"`` only when every component value is ``"ok"``
    or starts with ``"ok ("`` (e.g. ``"ok (groq)"``).
    """
    components = _check_components()
    all_ok = all(
        v == "ok" or v.startswith("ok (")
        for v in components.model_dump().values()
    )

    return HealthResponse(
        status     = "ok" if all_ok else "degraded",
        version    = APP_VERSION,
        timestamp  = datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        components = components,
    )


@app.post("/analyze", response_model=AnalyzeResponse, summary="Analyze query")
def analyze(request: AnalyzeRequest) -> AnalyzeResponse:
    """Classify a query using the heuristic analyzer."""
    try:
        return _analyzer.analyze(request.query)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/route", response_model=RouteDecision, summary="Route query")
def route(request: AnalyzeRequest) -> RouteDecision:
    """Analyze a query and return a routing decision."""
    try:
        analysis = _analyzer.analyze(request.query)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    try:
        return _engine.decide(analysis)
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/chat", response_model=ChatResponse, summary="Chat – full inference")
def chat(
    request: AnalyzeRequest,
    inference: InferenceService = Depends(get_inference_service),
) -> ChatResponse:
    """
    Run the full inference pipeline.

    Uses the provider selected by ``LLM_PROVIDER``.  When Groq is active,
    ``model_id``, token counts, and ``provider_latency_ms`` are populated
    from the actual API response.  When mock is active those fields are
    ``null``.
    """
    try:
        return inference.run(request.query)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
