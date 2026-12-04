"""
NeuroRoute frontend display helpers – Phase 6.

Pure functions for formatting, colouring and classifying API responses.
No Streamlit imports here, so every helper is trivially unit-testable.

Design rules
------------
* Unavailable metrics always render as "N/A" — never 0 or a fabricated value.
* Route colours are the single source of truth for the whole UI.
* These functions never raise on missing keys; they degrade to N/A.
"""

from typing import Any, Optional

# ---------------------------------------------------------------------------
# Route colours (single source of truth)
# ---------------------------------------------------------------------------

ROUTE_COLORS: dict[str, str] = {
    "quick":     "#22c55e",   # green
    "balanced":  "#f59e0b",   # amber
    "reasoning": "#a855f7",   # purple
    "code":      "#38bdf8",   # sky (reserved)
    "rag":       "#f472b6",   # pink (reserved)
}

COMPLEXITY_COLORS: dict[str, str] = {
    "LOW":    "#22c55e",
    "MEDIUM": "#f59e0b",
    "HIGH":   "#a855f7",
}


def route_color(route: Optional[str]) -> str:
    """Return the hex colour for a route name, defaulting to slate."""
    if not route:
        return "#64748b"
    return ROUTE_COLORS.get(route.lower(), "#64748b")


def complexity_color(complexity: Optional[str]) -> str:
    """Return the hex colour for a complexity tier."""
    if not complexity:
        return "#64748b"
    return COMPLEXITY_COLORS.get(complexity.upper(), "#64748b")


# ---------------------------------------------------------------------------
# Metric formatting
# ---------------------------------------------------------------------------


def fmt(value: Any, suffix: str = "", ndigits: int = 1) -> str:
    """
    Format a numeric metric for display.

    Returns ``N/A`` for None, missing, or non-numeric values — never a
    fabricated 0.
    """
    if value is None:
        return "N/A"
    if isinstance(value, bool):        # bools are ints; treat as unavailable
        return "N/A"
    if isinstance(value, (int, float)):
        try:
            return f"{value:,.{ndigits}f}{suffix}"
        except (ValueError, TypeError):
            return "N/A"
    return "N/A"


def fmt_tokens(value: Any) -> str:
    """Format a token count; N/A when unavailable (mock provider)."""
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        return "N/A"
    return f"{int(value):,}"


def fmt_ms(value: Any) -> str:
    """Format a latency in milliseconds."""
    return fmt(value, suffix=" ms", ndigits=1)


def inference_source_badge(is_mock: Optional[bool]) -> str:
    """
    Return a human-readable badge describing the inference source.

    'SIMULATED' for mock responses, 'LIVE AI' for real provider responses,
    'UNKNOWN' when the flag is missing.
    """
    if is_mock is None:
        return "UNKNOWN"
    return "SIMULATED" if is_mock else "LIVE AI"


def is_real_inference(chat_response: dict) -> bool:
    """True when the response came from a real provider (is_mock is False)."""
    return chat_response.get("is_mock") is False


# ---------------------------------------------------------------------------
# Session statistics
# ---------------------------------------------------------------------------


def session_stats(history: list[dict]) -> dict:
    """
    Compute aggregate session statistics from the inference history.

    Only counts successful responses (those with a 'response' key).
    Latency and token figures come straight from measured API values —
    nothing is estimated or extrapolated.

    Returns
    -------
    dict with keys: success_count, avg_latency_ms, total_tokens,
                    route_distribution
    """
    successful = [h for h in history if isinstance(h, dict) and "response" in h]

    if not successful:
        return {
            "success_count":     0,
            "avg_latency_ms":   None,
            "total_tokens":     None,
            "route_distribution": {},
        }

    latencies = [
        h["latency_ms"]
        for h in successful
        if isinstance(h.get("latency_ms"), (int, float))
    ]
    avg_latency = (
        round(sum(latencies) / len(latencies), 1) if latencies else None
    )

    # All-or-nothing: report the token total only when EVERY successful
    # response reports tokens.  A partial sum would understate true
    # consumption (e.g. a provider switch mid-session), which is misleading.
    token_values = [h.get("total_tokens") for h in successful]
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in token_values):
        total_tokens = int(sum(token_values))
    else:
        total_tokens = None

    route_distribution: dict[str, int] = {}
    for h in successful:
        route = h.get("selected_route") or "unknown"
        route_distribution[route] = route_distribution.get(route, 0) + 1

    return {
        "success_count":       len(successful),
        "avg_latency_ms":      avg_latency,
        "total_tokens":        total_tokens,
        "route_distribution":  route_distribution,
    }


# ---------------------------------------------------------------------------
# Example queries
# ---------------------------------------------------------------------------

EXAMPLE_QUERIES: list[dict[str, str]] = [
    {
        "label":  "⚡ LOW — Quick lookup",
        "query":  "What is RAM?",
        "complexity": "LOW",
    },
    {
        "label":  "⚖️ MEDIUM — Explanation",
        "query":  "Explain how neural networks work.",
        "complexity": "MEDIUM",
    },
    {
        "label":  "🧠 HIGH — Reasoning",
        "query":  "Compare CNN, RNN and Transformers with mathematical reasoning.",
        "complexity": "HIGH",
    },
]


# ---------------------------------------------------------------------------
# Phase 7C — classifier display helpers
# ---------------------------------------------------------------------------

# Human-readable labels for classification_source values.
_SOURCE_LABELS: dict[str, str] = {
    "heuristic":              "heuristic only",
    "ml":                     "ML only",
    "hybrid_agree":           "both agree",
    "hybrid_ml_wins":         "ML wins (higher)",
    "hybrid_heuristic_wins":  "heuristic wins (never-downgrade)",
    "heuristic_fallback":     "fallback to heuristic",
}


def classifier_source_label(source: str | None) -> str:
    """Return a readable label for a classification_source string."""
    if not source:
        return "—"
    return _SOURCE_LABELS.get(source, source)


def fmt_probability(value: Any) -> str:
    """
    Format an ML class probability for display.

    Returns ``N/A`` for None; a percentage string with 1 decimal for floats.
    Labelled as a score, not confidence, in every surrounding context.
    """
    if value is None or isinstance(value, bool):
        return "N/A"
    if isinstance(value, (int, float)):
        return f"{float(value) * 100:.1f}%"
    return "N/A"


# ---------------------------------------------------------------------------
# Phase 8 — quality verification display helpers
# ---------------------------------------------------------------------------

_QUALITY_STATUS_COLORS: dict[str, str] = {
    "pass": "#22c55e",   # green
    "fail": "#ef4444",   # red
    "skip": "#64748b",   # slate (mock provider)
    "error": "#f59e0b",  # amber
}


def quality_status_color(status: str | None) -> str:
    """Return the hex colour for a quality_status string."""
    if not status:
        return "#64748b"
    return _QUALITY_STATUS_COLORS.get(status.lower(), "#64748b")


def fmt_quality_score(score: Any) -> str:
    """
    Format a quality score for display.

    Returns ``N/A`` for None; a percentage string otherwise.
    Always accompanied by the disclaimer that this is a heuristic estimate.
    """
    if score is None or isinstance(score, bool):
        return "N/A"
    if isinstance(score, (int, float)):
        return f"{float(score) * 100:.0f}%"
    return "N/A"


# ---------------------------------------------------------------------------
# Phase 9 — cost display helpers
# ---------------------------------------------------------------------------

def fmt_cost(value: Any, decimals: int = 6) -> str:
    """
    Format an estimated cost in USD for display.

    Returns ``N/A`` for None.  Always accompanied by context that this
    is an estimate, not an actual charge.
    """
    if value is None or isinstance(value, bool):
        return "N/A"
    if isinstance(value, (int, float)):
        return f"${float(value):.{decimals}f}"
    return "N/A"
