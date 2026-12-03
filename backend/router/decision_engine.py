"""
Routing Decision Engine – NeuroRoute Phase 3.

Consumes the ``AnalyzeResponse`` produced by the QueryAnalyzer and maps it
to a ``RouteDecision`` that tells the rest of the pipeline which execution
path and model tier to use.

Design contract
---------------
* Public interface: ``RoutingEngine.decide(analysis: AnalyzeResponse) -> RouteDecision``.
* The routing *policy* is isolated in ``_ROUTING_POLICY`` — a plain dict that
  maps ``Complexity`` → ``(Route, ModelTier)``.  Swapping to a cost-aware or
  ML-driven policy means replacing that dict (or subclassing and overriding
  ``_select_route``); nothing else changes.
* No latency figures, costs or confidence scores are fabricated.
* ``routing_method`` is always ``"policy"`` for this deterministic engine.
"""

from backend.schemas import (
    AnalyzeResponse,
    Complexity,
    ModelTier,
    Route,
    RouteDecision,
    TaskType,
)

# ---------------------------------------------------------------------------
# Routing policy table
# ---------------------------------------------------------------------------
# Each entry maps a Complexity tier to the (Route, ModelTier) pair that
# should handle it.  This is the *only* place that needs to change when
# adding cost-aware routing, A/B testing, or new tiers.

_ROUTING_POLICY: dict[Complexity, tuple[Route, ModelTier]] = {
    Complexity.LOW:    (Route.QUICK,     ModelTier.LIGHTWEIGHT),
    Complexity.MEDIUM: (Route.BALANCED,  ModelTier.INTERMEDIATE),
    Complexity.HIGH:   (Route.REASONING, ModelTier.ADVANCED),
}

# Human-readable description for each route, used in routing_reason.
_ROUTE_DESCRIPTIONS: dict[Route, str] = {
    Route.QUICK:     "lightweight model tier for fast, low-cost responses",
    Route.BALANCED:  "intermediate model tier balancing quality and cost",
    Route.REASONING: "advanced model tier for complex multi-step reasoning",
}


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


class RoutingEngine:
    """
    Stateless routing engine.

    Usage::

        engine   = RoutingEngine()
        decision = engine.decide(analyzer.analyze("Explain backpropagation."))
    """

    def decide(self, analysis: AnalyzeResponse) -> RouteDecision:
        """
        Map an ``AnalyzeResponse`` to a ``RouteDecision``.

        Parameters
        ----------
        analysis:
            The full result from ``QueryAnalyzer.analyze()``.

        Returns
        -------
        RouteDecision
            Contains the selected route, model tier, and a plain-English
            explanation of why that route was chosen.

        Raises
        ------
        ValueError
            If ``analysis.complexity`` is not covered by the routing policy.
            This should never happen in practice because ``Complexity`` is an
            enum with a fixed set of values, but the explicit check prevents
            silent mis-routing if the policy table is accidentally incomplete.
        """
        route, tier = self._select_route(analysis.complexity)
        reason = self._build_reason(analysis, route)

        return RouteDecision(
            task_type      = analysis.task_type,
            complexity     = analysis.complexity,
            selected_route = route,
            model_tier     = tier,
            routing_reason = reason,
            routing_method = "policy",
        )

    @staticmethod
    def health_check() -> bool:
        """Return True; the engine has no external dependencies to probe."""
        return True

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _select_route(complexity: Complexity) -> tuple[Route, ModelTier]:
        """
        Look up ``complexity`` in the policy table.

        Separated from ``decide`` so a subclass can override just the
        selection logic (e.g. to inject cost constraints) without
        reproducing the full ``decide`` method.
        """
        try:
            return _ROUTING_POLICY[complexity]
        except KeyError:
            raise ValueError(
                f"No routing policy entry for complexity '{complexity}'. "
                f"Valid values: {list(_ROUTING_POLICY.keys())}"
            )

    @staticmethod
    def _build_reason(analysis: AnalyzeResponse, route: Route) -> str:
        """
        Compose a plain-English explanation of the routing decision.

        The explanation names every input that influenced the choice so that
        operators can audit decisions without reading the source code.
        """
        route_desc = _ROUTE_DESCRIPTIONS.get(route, route.value)
        return (
            f"Query classified as '{analysis.task_type.value}' with "
            f"{analysis.complexity.value} complexity. "
            f"Routing policy maps {analysis.complexity.value} → {route.value} "
            f"({route_desc}). "
            f"Routing method: policy (deterministic, not probabilistic)."
        )
