"""
Adaptive Routing Engine – NeuroRoute Phase 10.

Adjusts the initial routing decision using historical inference statistics
from the SQLite repository.  The existing deterministic ``RoutingEngine``
remains the baseline policy; this component can only PROMOTE one tier
above the baseline, never demote.

What this is NOT
----------------
* NOT reinforcement learning — a deterministic threshold comparison, not
  an online learning algorithm.
* NOT a proven causal improvement — historical statistics are observational
  and confounded (different queries land on different routes).
* NOT a retraining of the ML classifier — the complexity classifier is
  untouched; this layer adjusts the ROUTE after classification.

Decision algorithm (deterministic, explainable)
-----------------------------------------------
Given the baseline route for a query's (task_type, complexity) group:

1.  Fetch per-route statistics within the configured history window,
    restricted to LIVE (non-mock), non-error initial attempts.
2.  If the baseline route has fewer than ``min_samples`` observations →
    COLD START: keep the baseline.  (No data, no promotion.)
3.  If the candidate route (one tier up) has fewer than ``min_samples``
    observations → INSUFFICIENT EVIDENCE: keep the baseline.
4.  Compute the baseline pass rate and the candidate pass rate.
    If the baseline pass rate is ABOVE ``baseline_max_quality`` (0.60),
    the baseline is performing well → keep it.
5.  The candidate must satisfy ALL of:
    - pass rate ≥ ``candidate_min_quality`` (0.75)
    - pass rate − baseline pass rate ≥ ``candidate_margin`` (0.10)
6.  Optional tie-breakers (advisory only, do not override rule 5):
    - user feedback: the candidate's helpful-rate must not be materially
      WORSE than the baseline's (when feedback exists on both sides).
    - cost: when both routes have pricing coverage, the candidate's mean
      cost must not exceed the baseline's by more than 3×.
      Missing feedback or cost is treated as UNAVAILABLE (never as zero
      and never as a veto).
    LATENCY IS MONITORED BUT NOT A DECISION INPUT: average latency per
    route is collected in the statistics and displayed on the dashboard,
    but no promotion gate compares latency between routes.  This is a
    deliberate engineering choice — latency differences between tiers
    are dominated by model size, and trading measured milliseconds
    against quality gates would encourage under-routing.  Latency data
    remains available for operators to inspect.
7.  On promotion: return the higher route; escalation limits are untouched
    (the promoted route is the INITIAL attempt; the ordinary Phase 8
    escalation chain still applies from there).
8.  Any repository or statistics failure → fall back to the baseline
    silently (logged), with adaptive_applied=False.

All thresholds and weights are provisional engineering choices documented
in this module and adjustable via environment variables.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

from backend.db.repository import InferenceRepository, RepositoryError
from backend.schemas import (
    AnalyzeResponse,
    Complexity,
    ModelTier,
    Route,
    RouteDecision,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Defaults (mirror config.py; kept here for direct instantiation in tests)
# ---------------------------------------------------------------------------

DEFAULT_MIN_SAMPLES:          int   = 10
DEFAULT_WINDOW_DAYS:          int   = 30
DEFAULT_BASELINE_MAX_QUALITY: float = 0.60
DEFAULT_CANDIDATE_MIN_QUALITY: float = 0.75
DEFAULT_CANDIDATE_MARGIN:     float = 0.10
DEFAULT_MAX_COST_RATIO:       float = 3.0   # candidate/baseline mean cost ceiling

# One-tier promotion ladder (never more than one step up).
_PROMOTION_LADDER: dict[Route, Route] = {
    Route.QUICK:    Route.BALANCED,
    Route.BALANCED: Route.REASONING,
    # REASONING cannot be promoted.
}

# Route → ModelTier for constructing promoted decisions.
_ROUTE_TIER: dict[Route, ModelTier] = {
    Route.QUICK:     ModelTier.LIGHTWEIGHT,
    Route.BALANCED:  ModelTier.INTERMEDIATE,
    Route.REASONING: ModelTier.ADVANCED,
}


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class AdaptiveDecision:
    """
    Outcome of one adaptive routing evaluation.

    Fields
    ------
    decision
        The final RouteDecision to use (baseline or promoted).
    baseline_route
        Route the baseline policy selected.
    adaptive_route
        Route after adaptive adjustment (== baseline when not applied).
    applied
        True when the adaptive layer changed the route.
    reason
        Human-readable, explainable decision rationale.
    sample_count
        Number of historical observations the decision was based on
        (max of baseline/candidate sample counts; 0 on cold start).
    statistics
        The per-route statistics dict used for the decision.
    """
    decision:         RouteDecision
    baseline_route:   Route
    adaptive_route:   Route
    applied:          bool
    reason:           str
    sample_count:     int
    statistics:       dict


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _rate(value) -> Optional[float]:
    """Coerce a possibly-None ratio to float; None stays None (never 0)."""
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------


class AdaptiveRouter:
    """
    History-aware overlay on the baseline routing engine.

    Usage::

        router = AdaptiveRouter(repository=repo)
        result = router.adjust(
            baseline_decision=engine.decide(analysis),
            analysis=analysis,
        )
        result.decision        # use this RouteDecision
        result.applied         # True when the route was promoted
    """

    def __init__(
        self,
        repository:              InferenceRepository,
        min_samples:             int   = DEFAULT_MIN_SAMPLES,
        window_days:             int   = DEFAULT_WINDOW_DAYS,
        baseline_max_quality:    float = DEFAULT_BASELINE_MAX_QUALITY,
        candidate_min_quality:   float = DEFAULT_CANDIDATE_MIN_QUALITY,
        candidate_margin:        float = DEFAULT_CANDIDATE_MARGIN,
        max_cost_ratio:          float = DEFAULT_MAX_COST_RATIO,
    ) -> None:
        if min_samples < 1:
            raise ValueError("min_samples must be >= 1")
        self._repo                  = repository
        self._min_samples           = min_samples
        self._window_days           = window_days
        self._baseline_max_quality  = baseline_max_quality
        self._candidate_min_quality = candidate_min_quality
        self._candidate_margin      = candidate_margin
        self._max_cost_ratio        = max_cost_ratio

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def adjust(
        self,
        baseline_decision: RouteDecision,
        analysis:          AnalyzeResponse,
    ) -> AdaptiveDecision:
        """
        Evaluate the baseline decision against historical statistics.

        Returns an ``AdaptiveDecision`` whose ``decision`` field is the
        RouteDecision the pipeline should use.  On ANY repository failure
        the baseline decision is returned unchanged with applied=False.
        """
        baseline_route = baseline_decision.selected_route
        candidate_route = _PROMOTION_LADDER.get(baseline_route)

        # No promotion possible from the top tier.
        if candidate_route is None:
            return AdaptiveDecision(
                decision       = baseline_decision,
                baseline_route = baseline_route,
                adaptive_route = baseline_route,
                applied        = False,
                reason         = (
                    f"Baseline route '{baseline_route.value}' is the highest "
                    "tier — no promotion possible."
                ),
                sample_count   = 0,
                statistics     = {},
            )

        # Fetch statistics — any failure falls back to baseline.
        try:
            stats = self._repo.get_route_stats(
                task_type   = analysis.task_type.value,
                complexity   = analysis.complexity.value,
                window_days  = self._window_days,
            )
        except (RepositoryError, Exception) as exc:
            logger.warning(
                "Adaptive statistics unavailable (%s) — using baseline route.",
                type(exc).__name__,
            )
            return AdaptiveDecision(
                decision       = baseline_decision,
                baseline_route = baseline_route,
                adaptive_route = baseline_route,
                applied        = False,
                reason         = (
                    "Historical statistics unavailable — fell back to the "
                    "baseline route."
                ),
                sample_count   = 0,
                statistics     = {},
            )

        base_stats  = stats.get(baseline_route.value, {})
        cand_stats  = stats.get(candidate_route.value, {})

        base_n = base_stats.get("sample_count", 0) or 0
        cand_n = cand_stats.get("sample_count", 0) or 0
        sample_count = max(base_n, cand_n)

        # --- Cold start: baseline has no data ---
        if base_n < self._min_samples:
            return self._keep(
                baseline_decision, baseline_route, stats, sample_count,
                reason=(
                    f"Cold start: only {base_n} baseline observations "
                    f"(need {self._min_samples}). Retaining baseline route."
                ),
            )

        # --- Insufficient candidate evidence ---
        if cand_n < self._min_samples:
            return self._keep(
                baseline_decision, baseline_route, stats, sample_count,
                reason=(
                    f"Insufficient evidence: candidate route "
                    f"'{candidate_route.value}' has {cand_n} observations "
                    f"(need {self._min_samples}). Retaining baseline route."
                ),
            )

        base_pass = _rate(base_stats.get("quality_pass_rate"))
        cand_pass = _rate(cand_stats.get("quality_pass_rate"))

        # Missing pass rates (no pass/fail attempts recorded) → cannot judge.
        if base_pass is None or cand_pass is None:
            return self._keep(
                baseline_decision, baseline_route, stats, sample_count,
                reason=(
                    "Quality pass rates unavailable for baseline or candidate "
                    "— cannot compare. Retaining baseline route."
                ),
            )

        # --- Baseline performing well → no promotion ---
        if base_pass > self._baseline_max_quality:
            return self._keep(
                baseline_decision, baseline_route, stats, sample_count,
                reason=(
                    f"Baseline pass rate {base_pass:.2f} exceeds "
                    f"{self._baseline_max_quality:.2f} — baseline performing "
                    "well; no promotion."
                ),
            )

        # --- Candidate quality gate ---
        if cand_pass < self._candidate_min_quality:
            return self._keep(
                baseline_decision, baseline_route, stats, sample_count,
                reason=(
                    f"Candidate pass rate {cand_pass:.2f} below required "
                    f"{self._candidate_min_quality:.2f}. Retaining baseline."
                ),
            )

        # --- Margin gate ---
        margin = cand_pass - base_pass
        if margin < self._candidate_margin:
            return self._keep(
                baseline_decision, baseline_route, stats, sample_count,
                reason=(
                    f"Candidate margin {margin:.2f} below required "
                    f"{self._candidate_margin:.2f}. Retaining baseline."
                ),
            )

        # --- Advisory: user feedback ---
        base_helpful = _rate(base_stats.get("helpful_rate"))
        cand_helpful = _rate(cand_stats.get("helpful_rate"))
        feedback_note = ""
        if (
            base_helpful is not None
            and cand_helpful is not None
            and (base_stats.get("feedback_count", 0) or 0) >= 5
            and (cand_stats.get("feedback_count", 0) or 0) >= 5
            and cand_helpful < base_helpful - 0.10
        ):
            return self._keep(
                baseline_decision, baseline_route, stats, sample_count,
                reason=(
                    f"Candidate user feedback ({cand_helpful:.2f} helpful) is "
                    f"materially worse than baseline ({base_helpful:.2f}). "
                    "Retaining baseline."
                ),
            )
        if base_helpful is None and cand_helpful is None:
            feedback_note = " No user feedback available (treated as unknown, not zero)."

        # --- Advisory: cost ceiling ---
        base_cost = base_stats.get("avg_cost_usd")
        cand_cost = cand_stats.get("avg_cost_usd")
        cost_note = ""
        if (
            base_cost is not None and cand_cost is not None
            and base_cost > 0
            and cand_cost / base_cost > self._max_cost_ratio
        ):
            return self._keep(
                baseline_decision, baseline_route, stats, sample_count,
                reason=(
                    f"Candidate mean cost (${cand_cost:.6f}) exceeds baseline "
                    f"(${base_cost:.6f}) by more than "
                    f"{self._max_cost_ratio:.0f}×. Retaining baseline."
                ),
            )
        if base_cost is None or cand_cost is None:
            cost_note = " Cost comparison unavailable for one or both routes."

        # --- PROMOTE ---
        promoted_reason = (
            f"Adaptive promotion: baseline '{baseline_route.value}' pass rate "
            f"{base_pass:.2f} is poor (< {self._baseline_max_quality:.2f}) on "
            f"{base_n} observations; candidate '{candidate_route.value}' pass "
            f"rate {cand_pass:.2f} (≥ {self._candidate_min_quality:.2f}) with "
            f"margin +{margin:.2f} on {cand_n} observations. "
            f"Promoted one tier.{feedback_note}{cost_note} "
            "Note: observational statistics, not a proven causal improvement."
        )

        promoted_decision = RouteDecision(
            task_type      = baseline_decision.task_type,
            complexity     = baseline_decision.complexity,
            selected_route = candidate_route,
            model_tier     = _ROUTE_TIER[candidate_route],
            routing_reason = promoted_reason,
            routing_method = "adaptive",
        )

        return AdaptiveDecision(
            decision       = promoted_decision,
            baseline_route = baseline_route,
            adaptive_route = candidate_route,
            applied        = True,
            reason         = promoted_reason,
            sample_count   = sample_count,
            statistics     = stats,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _keep(
        baseline_decision: RouteDecision,
        baseline_route:    Route,
        stats:             dict,
        sample_count:      int,
        reason:            str,
    ) -> AdaptiveDecision:
        return AdaptiveDecision(
            decision       = baseline_decision,
            baseline_route = baseline_route,
            adaptive_route = baseline_route,
            applied        = False,
            reason         = reason,
            sample_count   = sample_count,
            statistics     = stats,
        )

    def health_check(self) -> bool:
        """True when the underlying repository is reachable."""
        try:
            return self._repo.health_check()
        except Exception:
            return False
