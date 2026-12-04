"""
Shared Pydantic models for NeuroRoute request / response validation.

All models live here so every layer (API, analyzer, future router) imports
from one place and stays in sync automatically.
"""

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class TaskType(str, Enum):
    """The seven task categories the analyzer can assign."""
    FACTUAL        = "factual"
    EXPLANATION    = "explanation"
    SUMMARIZATION  = "summarization"
    CODING         = "coding"
    MATHEMATICS    = "mathematics"
    REASONING      = "reasoning"
    GENERAL        = "general"


class Complexity(str, Enum):
    """
    Three-tier complexity scale produced by the heuristic analyzer.
    A future ML classifier may add finer granularity without breaking
    anything that depends on these three values.
    """
    LOW    = "LOW"
    MEDIUM = "MEDIUM"
    HIGH   = "HIGH"


class Route(str, Enum):
    """
    Named execution paths through the inference pipeline.

    QUICK      – lightweight model, lowest latency and cost.
    BALANCED   – intermediate model, moderate latency and cost.
    REASONING  – advanced model, highest capability.

    CODE and RAG are reserved for future optional routes (Day 4).
    """
    QUICK     = "quick"
    BALANCED  = "balanced"
    REASONING = "reasoning"
    CODE      = "code"      # reserved – Day 4
    RAG       = "rag"       # reserved – Day 4


class ModelTier(str, Enum):
    """
    Abstract model tier assigned to a route.
    Decoupled from any specific provider so the routing engine never
    hardcodes a model name.
    """
    LIGHTWEIGHT  = "lightweight"
    INTERMEDIATE = "intermediate"
    ADVANCED     = "advanced"


# ---------------------------------------------------------------------------
# Sub-models
# ---------------------------------------------------------------------------


class QueryFeatures(BaseModel):
    """
    Raw text signals extracted from the query.
    These are the inputs to the complexity and task-type heuristics,
    and will become feature vectors for the ML classifier in Phase 2.
    """
    word_count:          int   = Field(..., ge=0, description="Number of whitespace-delimited tokens")
    char_count:          int   = Field(..., ge=0, description="Total character count")
    sentence_count:      int   = Field(..., ge=0, description="Approximate sentence count (split on . ! ?)")
    reasoning_keywords:  int   = Field(..., ge=0, description="Hits against the reasoning keyword list")
    coding_keywords:     int   = Field(..., ge=0, description="Hits against the coding keyword list")
    math_indicators:     int   = Field(..., ge=0, description="Math symbols and numeric expressions found")
    question_marks:      int   = Field(..., ge=0, description="Number of '?' characters")
    has_code_block:      bool  = Field(..., description="True if the query contains a fenced code block")


# ---------------------------------------------------------------------------
# API request / response – analyzer
# ---------------------------------------------------------------------------


class AnalyzeRequest(BaseModel):
    """Body expected by POST /analyze."""
    query: str = Field(..., description="The user query to classify")

    @field_validator("query")
    @classmethod
    def query_must_not_be_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Query must not be empty or whitespace-only")
        return v


class AnalyzeResponse(BaseModel):
    """
    Full analysis result returned by POST /analyze.

    ``analysis_method`` is always set to ``"heuristic"`` until a trained
    ML model is wired in.  This field lets callers know not to treat the
    classification as a probabilistic score.

    Phase 7C adds the optional ``classification`` sub-object.  Existing
    clients that do not read the new field are unaffected.
    """
    task_type:       TaskType   = Field(..., description="Detected task category")
    complexity:      Complexity = Field(..., description="LOW / MEDIUM / HIGH")
    features:        QueryFeatures
    analysis_method: str        = Field(..., description="'heuristic' or 'ml_classifier'")
    explanation:     str        = Field(..., description="Human-readable rationale for the classification")

    # Phase 7C — hybrid classifier detail (optional, backward-compatible)
    classifier_mode:          Optional[str]              = Field(default=None, description="'heuristic'|'ml'|'hybrid'")
    classification_source:    Optional[str]              = Field(default=None, description="Which classifier determined the final answer")
    heuristic_complexity:     Optional[str]              = Field(default=None, description="Raw heuristic prediction")
    ml_complexity:            Optional[str]              = Field(default=None, description="Raw ML prediction, null when unavailable")
    ml_probability:           Optional[float]            = Field(default=None, description="ML max class score (uncalibrated, NOT confidence)")
    ml_probabilities:         Optional[dict[str, float]] = Field(default=None, description="Per-class ML scores (uncalibrated)")
    classification_latency_ms: Optional[float]           = Field(default=None, description="Classification step wall-clock time (ms)")
    classification_reason:    Optional[str]              = Field(default=None, description="Human-readable decision explanation")
    ml_available:             Optional[bool]             = Field(default=None, description="Whether ML artifact is loaded")


# ---------------------------------------------------------------------------
# API request / response – routing engine
# ---------------------------------------------------------------------------


class RouteDecision(BaseModel):
    """
    Routing decision returned by POST /route.

    Fields
    ------
    task_type       Detected task category from the analyzer.
    complexity      Complexity tier from the analyzer (LOW / MEDIUM / HIGH).
    selected_route  The named execution path chosen for this query.
    model_tier      Abstract model tier assigned to the route.
    routing_reason  Human-readable explanation of why this route was chosen.
    routing_method  Always ``"policy"`` for the deterministic engine;
                    a future cost-aware router would set a different value.
    """
    task_type:      TaskType   = Field(..., description="Detected task category")
    complexity:     Complexity = Field(..., description="Complexity tier from the analyzer")
    selected_route: Route      = Field(..., description="Chosen execution path")
    model_tier:     ModelTier  = Field(..., description="Abstract model tier for the route")
    routing_reason: str        = Field(..., description="Human-readable routing rationale")
    routing_method: str        = Field(..., description="'policy' for deterministic routing")


# ---------------------------------------------------------------------------
# API request / response – inference / chat
# ---------------------------------------------------------------------------


class ChatResponse(BaseModel):
    """
    Full inference result returned by POST /chat.

    Every field either comes directly from an upstream component or is
    measured from real execution — nothing is fabricated.

    Core fields (Phase 4)
    ---------------------
    query           The original query string, echoed back for traceability.
    response        The text produced by the provider.
    task_type       Task category assigned by the analyzer.
    complexity      Complexity tier assigned by the analyzer (LOW/MEDIUM/HIGH).
    selected_route  Execution path chosen by the routing engine.
    model_tier      Abstract model tier for the chosen route.
    routing_reason  Human-readable explanation of the routing decision.
    provider        Identifier of the provider that generated the response.
    is_mock         True when the response is simulated, not AI-generated.
    latency_ms      Actual wall-clock time for the provider call,
                    measured with time.perf_counter().  Not an estimate.

    Extended fields (Phase 5 – optional, null when not available)
    -------------------------------------------------------------
    model_id            Specific model that produced the response.
    prompt_tokens       Input tokens consumed (from API).
    completion_tokens   Output tokens generated (from API).
    total_tokens        Sum of prompt + completion tokens (from API).
    provider_latency_ms Wall-clock time for the provider API call (ms).
    total_latency_ms    Wall-clock time for the entire pipeline (ms),
                        including analysis and routing overhead.
    is_truncated        True when the provider's finish_reason was "length"
                        (completion hit its token limit).  None for mock.
    """
    # Core fields — always present
    query:          str        = Field(..., description="Original user query")
    response:       str        = Field(..., description="Provider response text")
    task_type:      TaskType   = Field(..., description="Detected task category")
    complexity:     Complexity = Field(..., description="Complexity tier")
    selected_route: Route      = Field(..., description="Chosen execution path")
    model_tier:     ModelTier  = Field(..., description="Abstract model tier")
    routing_reason: str        = Field(..., description="Routing rationale")
    provider:       str        = Field(..., description="Provider identifier")
    is_mock:        bool       = Field(..., description="True if response is simulated")
    latency_ms:     float      = Field(..., ge=0.0, description="Measured provider call latency in milliseconds")

    # Extended fields — optional, null for mock provider
    model_id:            Optional[str]   = Field(default=None, description="Specific model used")
    prompt_tokens:       Optional[int]   = Field(default=None, description="Input tokens (from API)")
    completion_tokens:   Optional[int]   = Field(default=None, description="Output tokens (from API)")
    total_tokens:        Optional[int]   = Field(default=None, description="Total tokens (from API)")
    provider_latency_ms: Optional[float] = Field(default=None, description="Provider API call latency in ms")
    total_latency_ms:    Optional[float] = Field(default=None, description="Full pipeline latency in ms")
    is_truncated:        Optional[bool]  = Field(default=None, description="True when the response hit its completion token limit")

    # Phase 7C — hybrid classifier detail (optional, backward-compatible)
    classifier_mode:          Optional[str]              = Field(default=None, description="'heuristic'|'ml'|'hybrid'")
    classification_source:    Optional[str]              = Field(default=None, description="Which classifier determined the final answer")
    heuristic_complexity:     Optional[str]              = Field(default=None, description="Raw heuristic prediction")
    ml_complexity:            Optional[str]              = Field(default=None, description="Raw ML prediction, null when unavailable")
    ml_probability:           Optional[float]            = Field(default=None, description="ML max class score (uncalibrated, NOT confidence)")
    ml_probabilities:         Optional[dict[str, float]] = Field(default=None, description="Per-class ML scores (uncalibrated)")
    classification_latency_ms: Optional[float]           = Field(default=None, description="Classification step wall-clock time (ms)")
    classification_reason:    Optional[str]              = Field(default=None, description="Human-readable decision explanation")
    ml_available:             Optional[bool]             = Field(default=None, description="Whether ML artifact is loaded")

    # Phase 8 — quality verification and escalation (optional, backward-compatible)
    # quality_score is a heuristic structural estimate in [0.0, 1.0].
    # It is NOT factual accuracy, semantic correctness, or calibrated confidence.
    quality_score:     Optional[float] = Field(default=None, description="Heuristic quality score [0.0-1.0]. NOT factual accuracy or calibrated confidence.")
    quality_status:    Optional[str]   = Field(default=None, description="'pass' | 'fail' | 'skip' (skipped for mock provider)")
    quality_signals:   Optional[dict]  = Field(default=None, description="Individual quality signal values {signal_name: bool}")
    initial_route:     Optional[str]   = Field(default=None, description="Route used for the first inference attempt")
    final_route:       Optional[str]   = Field(default=None, description="Route used for the response returned to the caller")
    escalation_count:  Optional[int]   = Field(default=None, description="Number of escalation steps taken (0 = no escalation)")
    escalation_reason: Optional[str]   = Field(default=None, description="Why escalation was triggered, or why it was skipped")
    attempt_history:   Optional[list]  = Field(default=None, description="Ordered list of attempt records (route, model_id, quality_score, tokens, latency_ms)")

    # Phase 9 — cost tracking and persistence (optional, backward-compatible)
    request_id:           Optional[str]   = Field(default=None, description="UUID assigned at persistence time")
    estimated_cost_usd:   Optional[float] = Field(default=None, description="ESTIMATE only. NOT actual charge. See cost disclaimer.")
    cost_model_id:        Optional[str]   = Field(default=None, description="Model ID used for cost pricing")
    persistence_ok:       Optional[bool]  = Field(default=None, description="True when the request was successfully persisted")

    # Phase 10 — adaptive routing (optional, backward-compatible)
    baseline_route:          Optional[str]  = Field(default=None, description="Route the baseline policy would choose")
    adaptive_route:          Optional[str]  = Field(default=None, description="Route the adaptive policy chose (equal to baseline when not applied)")
    adaptive_applied:        Optional[bool] = Field(default=None, description="True when adaptive routing changed the initial route")
    adaptive_reason:         Optional[str]  = Field(default=None, description="Human-readable explanation of the adaptive decision")
    adaptive_sample_count:   Optional[int]  = Field(default=None, description="Number of historical observations the decision was based on")
    adaptive_statistics:     Optional[dict] = Field(default=None, description="Historical statistics per route/model used in the decision")
