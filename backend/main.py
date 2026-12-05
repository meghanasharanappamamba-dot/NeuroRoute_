"""
NeuroRoute – FastAPI application.

Phase 1: GET /  GET /health
Phase 2: POST /analyze  (heuristic query analyzer)
Phase 3: POST /route    (routing decision engine)
Phase 4: POST /chat     (mock inference pipeline)
Phase 5: provider selection via LLM_PROVIDER env var (mock | groq)
Phase 7C: hybrid ML complexity classifier
Phase 8: quality verification and escalation
Phase 9: SQLite persistence, cost estimation, analytics endpoints
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from backend.config import ConfigurationError, load_settings
from backend.db.cost_estimator import CostEstimator, PRICING_DISCLAIMER
from backend.db.repository import InferenceRepository, RepositoryError, new_request_id
from backend.inference import InferenceService
from backend.ml.hybrid import HybridComplexityClassifier
from backend.providers.base import LLMProvider, ProviderError
from backend.providers.mock_provider import MockLLMProvider
from backend.router.adaptive_router import AdaptiveRouter
from backend.router.analyzer import QueryAnalyzer
from backend.router.decision_engine import RoutingEngine
from backend.router.quality_verifier import QualityVerifier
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
# Factories
# ---------------------------------------------------------------------------

def _build_provider() -> LLMProvider:
    settings = load_settings()
    if settings.llm_provider == "mock":
        logger.info("Provider: mock")
        return MockLLMProvider()
    if settings.llm_provider == "groq":
        from backend.providers.groq_provider import GroqLLMProvider
        logger.info("Provider: groq")
        return GroqLLMProvider(settings)
    raise ConfigurationError(
        f"Unknown LLM_PROVIDER value '{settings.llm_provider}'. "
        "Valid options: 'mock', 'groq'."
    )


def _build_classifier() -> HybridComplexityClassifier:
    settings = load_settings()
    artifact_path = Path(settings.ml_artifact_path) if settings.ml_artifact_path else None
    clf = HybridComplexityClassifier(
        mode          = settings.classifier_mode,
        ml_threshold  = settings.ml_threshold,
        artifact_path = artifact_path,
    )
    clf.load_ml()
    return clf


def _build_verifier() -> QualityVerifier:
    return QualityVerifier(threshold=load_settings().quality_threshold)


def _build_repository() -> InferenceRepository:
    repo = InferenceRepository(db_path=load_settings().db_path)
    repo.init_schema()
    return repo


def _build_cost_estimator() -> Optional[CostEstimator]:
    if load_settings().cost_tracking:
        return CostEstimator()
    return None


def _build_adaptive_router() -> Optional[AdaptiveRouter]:
    """Build the adaptive routing overlay from configuration."""
    s = load_settings()
    if not s.adaptive_enabled:
        return None
    return AdaptiveRouter(
        repository             = _repository,
        min_samples            = s.adaptive_min_samples,
        window_days            = s.adaptive_window_days,
        baseline_max_quality   = s.adaptive_baseline_max_quality,
        candidate_min_quality  = s.adaptive_candidate_min_quality,
        candidate_margin       = s.adaptive_candidate_margin,
    )


# ---------------------------------------------------------------------------
# Shared instances (built once at startup)
# ---------------------------------------------------------------------------

_settings     = load_settings()
_classifier   = _build_classifier()
_analyzer     = QueryAnalyzer(classifier=_classifier)
_engine       = RoutingEngine()
_provider     = _build_provider()
_verifier     = _build_verifier()
_repository   = _build_repository()
_cost_estimator = _build_cost_estimator()
_adaptive     = _build_adaptive_router()
_inference    = InferenceService(
    provider           = _provider,
    analyzer           = _analyzer,
    verifier           = _verifier,
    repository         = _repository,
    cost_estimator     = _cost_estimator,
    adaptive_router    = _adaptive,
    escalation_enabled = _settings.escalation_enabled,
    max_escalations    = _settings.max_escalations,
)


# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------

def get_inference_service() -> InferenceService:
    return _inference


def get_repository() -> InferenceRepository:
    return _repository


# ---------------------------------------------------------------------------
# Health models
# ---------------------------------------------------------------------------


class WelcomeResponse(BaseModel):
    message: str
    version: str
    docs: str


class ComponentStatus(BaseModel):
    query_analyzer:    str
    routing_engine:    str
    adaptive_router:   str   # Phase 10
    inference_service: str
    ml_classifier:     str
    quality_verifier:  str
    cost_tracker:      str    # Phase 9: now operational
    persistence:       str    # Phase 9: SQLite status
    provider_registry: str


class HealthResponse(BaseModel):
    status:     str
    version:    str
    timestamp:  str
    components: ComponentStatus


# ---------------------------------------------------------------------------
# Health helpers
# ---------------------------------------------------------------------------


def _probe(component, name: str) -> str:
    try:
        return "ok" if component.health_check() else "error"
    except Exception:
        return "error"


def _classifier_status(clf: HybridComplexityClassifier) -> str:
    if clf.mode == "heuristic":
        return "ok (heuristic)"
    return f"ok ({clf.mode}/{'ml_loaded' if clf.ml_available else 'heuristic_fallback'})"


def _check_components() -> ComponentStatus:
    inference_ok = _probe(_inference, "inference_service")
    if inference_ok == "ok":
        inference_ok = f"ok ({_provider.provider_id})"

    s = load_settings()
    verifier_detail = (
        f"ok (threshold={s.quality_threshold:.2f}, "
        f"escalation={'on' if s.escalation_enabled else 'off'}, "
        f"max={s.max_escalations})"
    )

    cost_detail = (
        f"ok (cost_tracking={'on' if s.cost_tracking else 'off'})"
        if _cost_estimator is not None else "ok (disabled)"
    )

    try:
        db_ok = _repository.health_check()
        persistence_detail = f"ok ({s.db_path})" if db_ok else "error"
    except Exception:
        persistence_detail = "error"

    if _adaptive is None:
        adaptive_detail = "ok (disabled)"
    else:
        try:
            healthy = _adaptive.health_check()
            adaptive_detail = (
                f"ok (min_samples={s.adaptive_min_samples}, "
                f"window={s.adaptive_window_days}d)"
                if healthy else "error (repository unreachable)"
            )
        except Exception:
            adaptive_detail = "error"

    return ComponentStatus(
        query_analyzer    = _probe(_analyzer,  "query_analyzer"),
        routing_engine    = _probe(_engine,    "routing_engine"),
        adaptive_router   = adaptive_detail,
        inference_service = inference_ok,
        ml_classifier     = _classifier_status(_classifier),
        quality_verifier  = verifier_detail,
        cost_tracker      = cost_detail,
        persistence       = persistence_detail,
        provider_registry = "not_implemented",
    )


# ---------------------------------------------------------------------------
# Analytics / feedback response models
# ---------------------------------------------------------------------------


class AnalyticsSummaryResponse(BaseModel):
    total_requests:           int
    avg_latency_ms:           Optional[float]
    avg_quality_score:        Optional[float]
    total_tokens:             Optional[int]
    missing_token_count:      int
    escalation_rate:          Optional[float]
    quality_pass_rate:        Optional[float]
    estimated_total_cost_usd: Optional[float]
    priced_request_count:     int
    route_distribution:       dict
    model_distribution:       dict
    cost_disclaimer:          str = PRICING_DISCLAIMER
    note:                     str = "Live and mock inferences are tracked separately via the is_mock filter."


class FeedbackRequest(BaseModel):
    request_id: str = Field(..., min_length=1)
    rating:     str = Field(..., pattern=r"^(helpful|not_helpful)$")


class FeedbackResponse(BaseModel):
    request_id: str
    rating:     str
    saved:      bool


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/", response_model=WelcomeResponse, summary="Welcome")
def root() -> WelcomeResponse:
    return WelcomeResponse(
        message="Welcome to NeuroRoute – Self-Optimizing AI Inference Architecture",
        version=APP_VERSION,
        docs="/docs",
    )


@app.get("/health", response_model=HealthResponse, summary="Health check")
def health() -> HealthResponse:
    components = _check_components()
    all_ok = all(
        v == "ok" or v.startswith("ok (")
        for v in components.model_dump().values()
    )
    return HealthResponse(
        status    = "ok" if all_ok else "degraded",
        version   = APP_VERSION,
        timestamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        components = components,
    )


@app.post("/analyze", response_model=AnalyzeResponse, summary="Analyze query")
def analyze(request: AnalyzeRequest) -> AnalyzeResponse:
    try:
        return _analyzer.analyze(request.query)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/route", response_model=RouteDecision, summary="Route query")
def route(request: AnalyzeRequest) -> RouteDecision:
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
    request:   AnalyzeRequest,
    inference: InferenceService = Depends(get_inference_service),
) -> ChatResponse:
    """
    Run the full inference pipeline.

    Phase 9: response now includes ``request_id``, ``estimated_cost_usd``
    (ESTIMATE only, NOT actual charge), and ``persistence_ok``.
    """
    try:
        return inference.run(request.query)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Phase 9 — analytics endpoints
# ---------------------------------------------------------------------------


@app.get("/analytics/summary", response_model=AnalyticsSummaryResponse,
         summary="Aggregate analytics summary")
def analytics_summary(
    is_mock: Optional[bool] = Query(None, description="Filter: true=mock, false=live, omit=all"),
    repo:    InferenceRepository = Depends(get_repository),
) -> AnalyticsSummaryResponse:
    """
    Return aggregate statistics across all persisted requests.

    Use ``is_mock=false`` to see only live (non-simulated) inferences.
    Cost figures are ESTIMATES only — not actual billing amounts.
    """
    try:
        data = repo.get_analytics_summary(is_mock=is_mock)
        return AnalyticsSummaryResponse(**data)
    except RepositoryError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/analytics/history", summary="Recent inference history")
def analytics_history(
    limit:   int            = Query(50,  ge=1, le=200, description="Rows per page"),
    offset:  int            = Query(0,   ge=0,         description="Pagination offset"),
    is_mock: Optional[bool] = Query(None, description="Filter: true=mock, false=live, omit=all"),
    repo:    InferenceRepository = Depends(get_repository),
) -> dict:
    """
    Return recent inference request rows, newest first.

    Does not include raw query text or AI response content (privacy).
    """
    try:
        rows = repo.get_history(limit=limit, offset=offset, is_mock=is_mock)
        return {
            "limit":  limit,
            "offset": offset,
            "count":  len(rows),
            "rows":   rows,
        }
    except RepositoryError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/analytics/models", summary="Per-model statistics")
def analytics_models(
    is_mock: Optional[bool] = Query(None, description="Filter: true=mock, false=live, omit=all"),
    repo:    InferenceRepository = Depends(get_repository),
) -> dict:
    """Return per-model aggregated statistics."""
    try:
        rows = repo.get_model_stats(is_mock=is_mock)
        return {
            "models":           rows,
            "cost_disclaimer":  PRICING_DISCLAIMER,
        }
    except RepositoryError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Phase 11 — benchmark results endpoint
# ---------------------------------------------------------------------------


@app.get("/analytics/benchmark", summary="Saved benchmark results")
def analytics_benchmark() -> dict:
    """
    Return the latest saved benchmark summaries (offline and live).

    Reads pre-computed files from the benchmarks/ directory —
    NO provider calls are made by this endpoint.
    """
    from pathlib import Path as _P
    bench_dir = _P(__file__).resolve().parent.parent / "benchmarks"
    payload: dict = {"offline": None, "live": None, "available": []}

    for mode in ("offline", "live"):
        summary = bench_dir / f"summary_{mode}.json"
        if summary.exists():
            try:
                with open(summary, encoding="utf-8") as f:
                    payload[mode] = json.load(f)
                payload["available"].append(mode)
            except (ValueError, OSError):
                continue   # unreadable file — skip, do not fail the endpoint

    if not payload["available"]:
        payload["note"] = (
            "No saved benchmark results. Run scripts/run_benchmark.py "
            "(offline, default) to generate them."
        )
    return payload


@app.get("/analytics/adaptive", summary="Adaptive routing statistics")
def analytics_adaptive(
    window_days: int = Query(30, ge=1, le=365, description="History window in days"),
    repo:    InferenceRepository = Depends(get_repository),
) -> dict:
    """
    Adaptive routing statistics and decision summaries.

    Returns the promotion count/rate, cold-start status, per-task route
    performance, and user feedback aggregates.  Statistics are heuristic
    observational estimates — NOT proven causal improvements.
    """
    try:
        summary = repo.get_adaptive_summary(window_days=window_days)
        # Also include the current route-level statistics (all tasks).
        route_stats = repo.get_route_stats(window_days=window_days)
        return {
            **summary,
            "route_stats":     route_stats,
            "disclaimer": (
                "Adaptive statistics are observational and confounded by "
                "query-mix differences between routes. They are not proof of "
                "causal improvement. Promotion decisions use deterministic "
                "threshold rules, not reinforcement learning."
            ),
        }
    except RepositoryError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/feedback", response_model=FeedbackResponse, summary="Submit feedback")
def feedback(
    request: FeedbackRequest,
    repo:    InferenceRepository = Depends(get_repository),
) -> FeedbackResponse:
    """
    Record helpful / not-helpful feedback for a completed request.

    Each request accepts at most one feedback record.  Submitting a
    second rating for the same ``request_id`` returns HTTP 409.
    """
    try:
        repo.save_feedback(
            request_id = request.request_id,
            rating     = request.rating,
        )
        return FeedbackResponse(
            request_id = request.request_id,
            rating     = request.rating,
            saved      = True,
        )
    except RepositoryError as exc:
        msg = str(exc)
        if "Duplicate" in msg:
            raise HTTPException(status_code=409, detail=msg) from exc
        if "not found" in msg.lower():
            raise HTTPException(status_code=404, detail=msg) from exc
        raise HTTPException(status_code=503, detail=msg) from exc
