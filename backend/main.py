"""
NeuroRoute – Day 1
FastAPI application.

Phase 1: GET /  GET /health
Phase 2: POST /analyze  (heuristic query analyzer)
"""

from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ValidationError

from backend.router.analyzer import QueryAnalyzer
from backend.schemas import AnalyzeRequest, AnalyzeResponse

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="NeuroRoute",
    description="Self-Optimizing AI Inference Architecture",
    version="0.1.0",
)

APP_VERSION = app.version

# Single shared analyzer instance (stateless, safe to reuse)
_analyzer = QueryAnalyzer()

# ---------------------------------------------------------------------------
# Health-check models  (kept local – not part of the shared schema contract)
# ---------------------------------------------------------------------------


class WelcomeResponse(BaseModel):
    message: str
    version: str
    docs: str


class ComponentStatus(BaseModel):
    # "ok" = operational   "not_implemented" = stub not yet built
    query_analyzer:   str
    routing_engine:   str
    provider_registry: str
    cost_tracker:     str


class HealthResponse(BaseModel):
    status: str      # "ok" | "degraded"
    version: str
    timestamp: str   # ISO-8601 UTC with millisecond precision
    components: ComponentStatus


# ---------------------------------------------------------------------------
# Health helpers
# ---------------------------------------------------------------------------

def _check_components() -> ComponentStatus:
    """
    Probe each subsystem and return its status string.

    Rules:
    - Call the component's own health_check() if it exists.
    - Return "not_implemented" for components that are plain stubs.
    - Return "error" if a live component raises during its probe.
    """
    # query_analyzer – real implementation exists since Phase 2
    try:
        qa_status = "ok" if _analyzer.health_check() else "error"
    except Exception:
        qa_status = "error"

    # Remaining components are stubs – honestly report them as such
    return ComponentStatus(
        query_analyzer=qa_status,
        routing_engine="not_implemented",
        provider_registry="not_implemented",
        cost_tracker="not_implemented",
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

    all_ok = all(
        v == "ok"
        for v in components.model_dump().values()
    )

    return HealthResponse(
        status="ok" if all_ok else "degraded",
        version=APP_VERSION,
        timestamp=datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        components=components,
    )


@app.post("/analyze", response_model=AnalyzeResponse, summary="Analyze query")
def analyze(request: AnalyzeRequest) -> AnalyzeResponse:
    """
    Classify an incoming query using the heuristic analyzer.

    Returns the detected ``task_type``, ``complexity`` tier, raw ``features``,
    ``analysis_method`` (always ``"heuristic"`` until an ML model is wired in),
    and a human-readable ``explanation`` of the classification decision.

    Raises HTTP 400 for empty or whitespace-only queries (caught by Pydantic
    validation before this handler is reached).
    """
    try:
        return _analyzer.analyze(request.query)
    except ValueError as exc:
        # Should only happen if the validator is somehow bypassed
        raise HTTPException(status_code=400, detail=str(exc)) from exc
