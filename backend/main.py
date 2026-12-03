"""
NeuroRoute – FastAPI application.

Phase 1: GET /  GET /health
Phase 2: POST /analyze  (heuristic query analyzer)
Phase 3: POST /route    (routing decision engine)
Phase 4: POST /chat     (mock inference pipeline)
"""

from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from backend.inference import InferenceService
from backend.providers.base import ProviderError
from backend.providers.mock_provider import MockLLMProvider
from backend.router.analyzer import QueryAnalyzer
from backend.router.decision_engine import RoutingEngine
from backend.schemas import AnalyzeRequest, AnalyzeResponse, ChatResponse, RouteDecision

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="NeuroRoute",
    description="Self-Optimizing AI Inference Architecture",
    version="0.1.0",
)

APP_VERSION = app.version

# Shared, stateless instances — safe to reuse across requests.
# The InferenceService owns its own analyzer and engine internally, but we
# also keep top-level instances for the /analyze and /route endpoints.
_analyzer  = QueryAnalyzer()
_engine    = RoutingEngine()
_provider  = MockLLMProvider()
_inference = InferenceService(provider=_provider)

# ---------------------------------------------------------------------------
# Health-check models  (kept local – not part of the shared schema contract)
# ---------------------------------------------------------------------------


class WelcomeResponse(BaseModel):
    message: str
    version: str
    docs: str


class ComponentStatus(BaseModel):
    # "ok" = operational   "not_implemented" = stub not yet built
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
    Probe each subsystem and return its status string.

    - ``"ok"``              — component is live and healthy.
    - ``"error"``           — component raised or returned False.
    - ``"not_implemented"`` — component has not been built yet.
    """
    return ComponentStatus(
        query_analyzer    = _probe(_analyzer,  "query_analyzer"),
        routing_engine    = _probe(_engine,    "routing_engine"),
        inference_service = _probe(_inference, "inference_service"),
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
    Report service health and the status of each registered subsystem.

    ``status`` is ``"ok"`` only when every component returns ``"ok"``.
    Components that have not been implemented yet report ``"not_implemented"``
    so operators are never misled into thinking an absent subsystem is healthy.
    """
    components = _check_components()
    all_ok = all(v == "ok" for v in components.model_dump().values())

    return HealthResponse(
        status     = "ok" if all_ok else "degraded",
        version    = APP_VERSION,
        timestamp  = datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        components = components,
    )


@app.post("/analyze", response_model=AnalyzeResponse, summary="Analyze query")
def analyze(request: AnalyzeRequest) -> AnalyzeResponse:
    """
    Classify an incoming query using the heuristic analyzer.

    Returns ``task_type``, ``complexity``, raw ``features``,
    ``analysis_method``, and a human-readable ``explanation``.
    """
    try:
        return _analyzer.analyze(request.query)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/route", response_model=RouteDecision, summary="Route query")
def route(request: AnalyzeRequest) -> RouteDecision:
    """
    Analyze a query and return a full routing decision.

    Returns ``task_type``, ``complexity``, ``selected_route``,
    ``model_tier``, ``routing_reason``, and ``routing_method``.
    """
    try:
        analysis = _analyzer.analyze(request.query)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        return _engine.decide(analysis)
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/chat", response_model=ChatResponse, summary="Chat – full inference")
def chat(request: AnalyzeRequest) -> ChatResponse:
    """
    Run the full inference pipeline and return a response.

    Internally runs: QueryAnalyzer → RoutingEngine → MockLLMProvider.

    Returns the original ``query``, provider ``response``, routing metadata
    (``task_type``, ``complexity``, ``selected_route``, ``model_tier``,
    ``routing_reason``), ``provider`` identifier, ``is_mock`` flag, and
    the measured ``latency_ms`` for the provider call.

    All mock responses are clearly labelled ``[SIMULATED]`` in the
    ``response`` field so callers are never misled about the content source.
    """
    try:
        return _inference.run(request.query)
    except ValueError as exc:
        # Empty / whitespace query or missing routing policy
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ProviderError as exc:
        # Provider could not handle this route (e.g. CODE/RAG not yet supported)
        raise HTTPException(status_code=502, detail=str(exc)) from exc
