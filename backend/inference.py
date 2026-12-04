"""
Inference Service – NeuroRoute Phase 4 / 5 / 7C / 8 / 9.

Pipeline:

    QueryAnalyzer → RoutingEngine → LLMProvider
                                ↓ (Phase 8)
                        QualityVerifier
                                ↓
                     (escalate if needed)
                                ↓
                     CostEstimator  (Phase 9)
                                ↓
                     InferenceRepository (Phase 9)
                                ↓
                        ChatResponse

Phase 9 additions
-----------------
* CostEstimator computes ESTIMATED USD cost from token usage.
  Returned as None when tokens or model pricing are unavailable.
  NEVER fabricates 0 — that would claim a cost where none is known.
* InferenceRepository persists metadata to SQLite after every successful
  inference.  A persistence failure NEVER discards the ChatResponse —
  the response is returned with persistence_ok=False and a logged warning.
* request_id (UUID4) is assigned here and echoed back in ChatResponse so
  callers can correlate the response with analytics endpoints.
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import Optional

from backend.db.cost_estimator import CostEstimator
from backend.db.repository import InferenceRepository, RepositoryError, new_request_id
from backend.providers.base import LLMProvider, ProviderError, ProviderResponse
from backend.router.adaptive_router import AdaptiveRouter, AdaptiveDecision
from backend.router.analyzer import QueryAnalyzer
from backend.router.decision_engine import RoutingEngine
from backend.router.quality_verifier import QualityResult, QualityVerifier, is_refusal_response
from backend.schemas import ChatResponse, Route, TaskType

logger = logging.getLogger(__name__)

# Escalation chain — order matters.
_ESCALATION_CHAIN: dict[Route, Route] = {
    Route.QUICK:    Route.BALANCED,
    Route.BALANCED: Route.REASONING,
    # Route.REASONING has no next tier.
}

# Provider errors that must NOT trigger escalation.
_NO_ESCALATE_PATTERNS = (
    "authentication",
    "api_key",
    "rate limit",
    "rate-limit",
    "rate_limit",
    "not found",          # model not found
    "unavailable",
    "safety",
    "content policy",
    "content_policy",
    "refus",              # refused, refusal
    "forbidden",
    "permission",
    "unauthorized",
)


def _is_non_escalatable_error(exc: ProviderError) -> bool:
    msg = str(exc).lower()
    return any(pat in msg for pat in _NO_ESCALATE_PATTERNS)


def _add_tokens(
    total: Optional[int],
    new: Optional[int],
) -> Optional[int]:
    """
    Add two Optional[int] token counts.

    Returns None if BOTH are None (no data at all).
    Returns the available value if only one is None.
    Never fabricates 0 for a missing value.
    """
    if total is None and new is None:
        return None
    return (total or 0) + (new or 0)


class InferenceService:
    """
    Orchestrates the full query-to-response pipeline with quality
    verification, automatic escalation, cost estimation, and persistence.

    Parameters
    ----------
    provider:
        Any LLMProvider implementation.
    analyzer:
        Optional pre-wired QueryAnalyzer (may carry HybridComplexityClassifier).
        When omitted a plain heuristic analyzer is created.
    verifier:
        Optional QualityVerifier instance.  When omitted quality checks are
        skipped (quality_status == "skip" in the response).
    repository:
        Optional InferenceRepository.  When omitted persistence is skipped
        (persistence_ok == None in the response).
    cost_estimator:
        Optional CostEstimator.  When omitted cost fields are None.
    escalation_enabled:
        Whether to escalate when the quality threshold is not met.
    max_escalations:
        Maximum number of escalation steps per request.  Default 1.
    """

    def __init__(
        self,
        provider:           LLMProvider,
        analyzer:           QueryAnalyzer | None     = None,
        verifier:           QualityVerifier | None   = None,
        repository:         InferenceRepository | None = None,
        cost_estimator:     CostEstimator | None     = None,
        adaptive_router:    AdaptiveRouter | None     = None,
        escalation_enabled: bool = True,
        max_escalations:    int  = 1,
    ) -> None:
        self._analyzer           = analyzer if analyzer is not None else QueryAnalyzer()
        self._engine             = RoutingEngine()
        self._provider           = provider
        self._verifier           = verifier
        self._repository         = repository
        self._cost_estimator     = cost_estimator
        self._adaptive_router    = adaptive_router
        self._escalation_enabled = escalation_enabled
        self._max_escalations    = max(0, max_escalations)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, query: str) -> ChatResponse:
        """
        Run the full inference pipeline for *query*.

        Returns a ChatResponse with Phase 8 quality and escalation fields
        populated.  All new fields default to None when verification is
        skipped.

        Raises
        ------
        ValueError
            Empty / whitespace query or missing routing policy.
        ProviderError
            Unrecoverable provider failure (authentication, model-not-found,
            etc.).  Rate-limit and safety errors also propagate here.
        """
        if not query or not query.strip():
            raise ValueError("Query must not be empty or whitespace-only")

        t_total_start = time.perf_counter()

        # Step 1: analyse + baseline route
        analysis = self._analyzer.analyze(query)
        decision = self._engine.decide(analysis)

        # Phase 10: adaptive adjustment (between baseline routing and inference)
        baseline_route    = decision.selected_route
        adaptive_decision: Optional[AdaptiveDecision] = None
        if self._adaptive_router is not None:
            try:
                adaptive_decision = self._adaptive_router.adjust(
                    baseline_decision = decision,
                    analysis          = analysis,
                )
                decision = adaptive_decision.decision
            except Exception as exc:
                # Adaptive failure must never break inference — keep baseline.
                logger.warning(
                    "Adaptive routing failed (%s) — using baseline route.",
                    type(exc).__name__,
                )
                adaptive_decision = None

        initial_route = decision.selected_route

        # Step 2: attempt loop
        current_route       = initial_route
        attempt_history: list[dict] = []
        escalation_count    = 0
        escalation_reason:  Optional[str] = None
        best_response:      Optional[ProviderResponse] = None
        best_quality:       Optional[QualityResult]    = None
        best_latency_ms:    float = 0.0

        # Aggregate token usage across all SUCCESSFUL attempts.
        agg_prompt_tokens:     Optional[int]   = None
        agg_completion_tokens: Optional[int]   = None
        agg_total_tokens:      Optional[int]   = None

        while True:
            # --- Single inference attempt ---
            t_attempt_start = time.perf_counter()
            try:
                resp = self._provider.generate(query, current_route)
            except ProviderError as exc:
                # Record the failed attempt then re-raise — no escalation.
                attempt_history.append({
                    "attempt":        len(attempt_history) + 1,
                    "route":          current_route.value,
                    "model_id":       None,
                    "error":          str(exc),
                    "quality_score":  None,
                    "quality_status": "error",
                    "latency_ms":     round((time.perf_counter() - t_attempt_start) * 1000, 3),
                    "prompt_tokens":  None,
                    "completion_tokens": None,
                    "total_tokens":   None,
                })
                raise

            attempt_latency = round((time.perf_counter() - t_attempt_start) * 1000, 3)

            # --- Quality check ---
            quality = self._verify(resp, query, analysis.task_type)

            # Aggregate tokens for this successful attempt.
            agg_prompt_tokens     = _add_tokens(agg_prompt_tokens,     resp.prompt_tokens)
            agg_completion_tokens = _add_tokens(agg_completion_tokens, resp.completion_tokens)
            agg_total_tokens      = _add_tokens(agg_total_tokens,      resp.total_tokens)

            attempt_history.append({
                "attempt":           len(attempt_history) + 1,
                "route":             current_route.value,
                "model_id":          resp.model_id,
                "quality_score":     quality.score if quality else None,
                "quality_status":    ("pass" if quality.passed else "fail") if quality else "skip",
                "quality_note":      "heuristic estimate, not factual accuracy" if quality else None,
                "latency_ms":        attempt_latency,
                "prompt_tokens":     resp.prompt_tokens,
                "completion_tokens": resp.completion_tokens,
                "total_tokens":      resp.total_tokens,
                "is_truncated":      resp.is_truncated,
            })

            # Keep best by quality score (or first if no quality).
            if best_response is None or (
                quality is not None
                and best_quality is not None
                and quality.score > best_quality.score
            ):
                best_response   = resp
                best_quality    = quality
                best_latency_ms = attempt_latency

            # --- Decide whether to escalate ---
            should_escalate = (
                self._escalation_enabled
                and self._verifier is not None
                and quality is not None
                and not quality.passed
                and not resp.is_mock           # never escalate mock responses
                and not is_refusal_response(resp.text)  # never escalate safety refusals
                and escalation_count < self._max_escalations
                and current_route in _ESCALATION_CHAIN
            )

            if should_escalate:
                next_route = _ESCALATION_CHAIN[current_route]
                escalation_reason = (
                    f"Quality score {quality.score:.2f} < threshold "
                    f"{quality.threshold:.2f} on route '{current_route.value}'. "
                    f"Escalating to '{next_route.value}'. "
                    f"Signals: {', '.join(s for s, v in quality.signals.items() if v) or 'none'}."
                )
                current_route = next_route
                escalation_count += 1
                continue  # next attempt

            # No more escalation — exit loop.
            if escalation_reason is None:
                # Explain why we did not escalate.
                if quality is None or resp.is_mock:
                    escalation_reason = "Quality verification skipped (mock provider)."
                elif is_refusal_response(resp.text):
                    escalation_reason = (
                        "No escalation: response is a safety or policy refusal. "
                        "Escalating would not change the outcome."
                    )
                elif quality.passed:
                    escalation_reason = (
                        f"No escalation needed: quality score {quality.score:.2f} "
                        f">= threshold {quality.threshold:.2f}."
                    )
                elif current_route not in _ESCALATION_CHAIN:
                    escalation_reason = (
                        f"Cannot escalate further: '{current_route.value}' is "
                        "the highest available route."
                    )
                elif escalation_count >= self._max_escalations:
                    escalation_reason = (
                        f"Maximum escalation attempts ({self._max_escalations}) reached."
                    )
                elif not self._escalation_enabled:
                    escalation_reason = "Escalation is disabled by configuration."
                else:
                    escalation_reason = "No escalation triggered."
            break

        t_total_end = time.perf_counter()
        total_latency_ms = round((t_total_end - t_total_start) * 1000, 3)

        # Use best_response (highest quality score across attempts).
        final_resp    = best_response
        final_quality = best_quality
        final_route   = current_route if escalation_count > 0 else initial_route
        # If the last attempt was worse, final_route should match best_response's route.
        # Reconstruct from attempt_history.
        if attempt_history:
            best_attempt = max(
                (a for a in attempt_history if a.get("quality_score") is not None),
                key=lambda a: a["quality_score"],
                default=attempt_history[-1],
            )
            final_route_str = best_attempt["route"]
        else:
            final_route_str = initial_route.value

        # Latency for the final chosen response's attempt.
        final_latency_ms = best_latency_ms

        # --- Phase 9: cost estimation ---
        estimated_cost_usd: Optional[float] = None
        cost_model_id:      Optional[str]   = None
        if self._cost_estimator is not None and not (final_resp.is_mock):
            estimated_cost_usd, cost_model_id = \
                self._cost_estimator.estimate_cost_for_attempts(attempt_history)

        # --- Phase 9: request ID ---
        request_id = new_request_id()

        result = ChatResponse(
            query               = query,
            response            = final_resp.text,
            task_type           = decision.task_type,
            complexity          = decision.complexity,
            selected_route      = Route(final_route_str),
            model_tier          = decision.model_tier,
            routing_reason      = decision.routing_reason,
            provider            = final_resp.provider,
            is_mock             = final_resp.is_mock,
            latency_ms          = final_latency_ms,
            # Phase 5 — provider fields from the final chosen response
            model_id            = final_resp.model_id,
            # Aggregated tokens across ALL successful attempts
            prompt_tokens       = agg_prompt_tokens,
            completion_tokens   = agg_completion_tokens,
            total_tokens        = agg_total_tokens,
            provider_latency_ms = final_resp.provider_latency_ms,
            total_latency_ms    = total_latency_ms,
            is_truncated        = final_resp.is_truncated,
            # Phase 7C — classifier fields
            classifier_mode           = analysis.classifier_mode,
            classification_source     = analysis.classification_source,
            heuristic_complexity      = analysis.heuristic_complexity,
            ml_complexity             = analysis.ml_complexity,
            ml_probability            = analysis.ml_probability,
            ml_probabilities          = analysis.ml_probabilities,
            classification_latency_ms = analysis.classification_latency_ms,
            classification_reason     = analysis.classification_reason,
            ml_available              = analysis.ml_available,
            # Phase 8 — quality and escalation
            quality_score     = final_quality.score    if final_quality else None,
            quality_status    = ("pass" if final_quality.passed else "fail") if final_quality else "skip",
            quality_signals   = final_quality.signals  if final_quality else None,
            initial_route     = initial_route.value,
            final_route       = final_route_str,
            escalation_count  = escalation_count,
            escalation_reason = escalation_reason,
            attempt_history   = attempt_history,
            # Phase 9 — cost and persistence
            request_id          = request_id,
            estimated_cost_usd  = estimated_cost_usd,
            cost_model_id       = cost_model_id,
            persistence_ok      = None,   # filled in after save attempt below
            # Phase 10 — adaptive routing
            baseline_route       = baseline_route.value,
            adaptive_route       = (
                adaptive_decision.adaptive_route.value
                if adaptive_decision else baseline_route.value
            ),
            adaptive_applied     = (
                adaptive_decision.applied if adaptive_decision else False
            ) if self._adaptive_router is not None else None,
            adaptive_reason      = (
                adaptive_decision.reason if adaptive_decision else None
            ) if self._adaptive_router is not None else None,
            adaptive_sample_count = (
                adaptive_decision.sample_count if adaptive_decision else None
            ) if self._adaptive_router is not None else None,
            adaptive_statistics   = (
                adaptive_decision.statistics if adaptive_decision else None
            ) if self._adaptive_router is not None else None,
        )

        # --- Phase 9: persist (failure must not suppress the response) ---
        persistence_ok: Optional[bool] = None
        if self._repository is not None:
            try:
                self._repository.save_request(
                    request_id         = request_id,
                    chat_response      = result,
                    estimated_cost_usd = estimated_cost_usd,
                    cost_model_id      = cost_model_id,
                )
                persistence_ok = True
            except RepositoryError as exc:
                persistence_ok = False
                logger.warning("Persistence failed for request %s: %s", request_id, exc)

        # Return with the finalised persistence status.
        return result.model_copy(update={"persistence_ok": persistence_ok})

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _verify(
        self,
        resp:      ProviderResponse,
        query:     str,
        task_type: TaskType,
    ) -> Optional[QualityResult]:
        """
        Run quality verification, or return None to skip.

        Verification is skipped for mock provider responses because
        structural signals applied to fixed "[SIMULATED …]" templates
        produce meaningless results that would cause spurious escalation.
        """
        if self._verifier is None or resp.is_mock:
            return None
        return self._verifier.verify(
            query        = query,
            response     = resp.text,
            task_type    = task_type,
            is_truncated = resp.is_truncated,
            finish_reason = resp.finish_reason,
        )

    # ------------------------------------------------------------------
    # Health check
    # ------------------------------------------------------------------

    def health_check(self) -> bool:
        """Return True if the provider reports itself healthy."""
        try:
            return self._provider.health_check()
        except Exception:
            return False
