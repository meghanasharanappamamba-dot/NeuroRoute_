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
# API request / response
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
    """
    task_type:       TaskType   = Field(..., description="Detected task category")
    complexity:      Complexity = Field(..., description="LOW / MEDIUM / HIGH")
    features:        QueryFeatures
    analysis_method: str        = Field(..., description="'heuristic' or 'ml_classifier'")
    explanation:     str        = Field(..., description="Human-readable rationale for the classification")
