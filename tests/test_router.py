"""
Tests for the RoutingEngine and POST /route endpoint – Phase 3.

Covers:
- Unit tests: RoutingEngine.decide() for all three complexity tiers
- Unit tests: policy table completeness and modularity
- Unit tests: routing_method is always "policy"
- Unit tests: routing_reason is non-empty and transparent
- API integration tests: POST /route for LOW / MEDIUM / HIGH queries
- API integration tests: invalid inputs (empty, whitespace, missing field)
- Health endpoint: routing_engine now reports "ok"
"""

import pytest
from fastapi.testclient import TestClient

from backend.main import app, _engine
from backend.router.analyzer import QueryAnalyzer
from backend.router.decision_engine import RoutingEngine, _ROUTING_POLICY
from backend.schemas import (
    Complexity,
    ModelTier,
    Route,
    RouteDecision,
    TaskType,
)

client   = TestClient(app)
analyzer = QueryAnalyzer()
engine   = RoutingEngine()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _decide(query: str) -> RouteDecision:
    """Full pipeline: analyze then route."""
    return engine.decide(analyzer.analyze(query))


# ===========================================================================
# Unit tests – RoutingEngine.decide()
# ===========================================================================


class TestRoutingPolicyMapping:
    """Each Complexity tier must map to the correct Route and ModelTier."""

    def test_low_complexity_routes_to_quick(self):
        decision = _decide("What is RAM?")
        assert decision.selected_route == Route.QUICK

    def test_low_complexity_uses_lightweight_tier(self):
        decision = _decide("What is RAM?")
        assert decision.model_tier == ModelTier.LIGHTWEIGHT

    def test_medium_complexity_routes_to_balanced(self):
        decision = _decide("Explain how neural networks work.")
        assert decision.selected_route == Route.BALANCED

    def test_medium_complexity_uses_intermediate_tier(self):
        decision = _decide("Explain how neural networks work.")
        assert decision.model_tier == ModelTier.INTERMEDIATE

    def test_high_complexity_routes_to_reasoning(self):
        decision = _decide(
            "Compare CNN, RNN and Transformers with mathematical reasoning."
        )
        assert decision.selected_route == Route.REASONING

    def test_high_complexity_uses_advanced_tier(self):
        decision = _decide(
            "Compare CNN, RNN and Transformers with mathematical reasoning."
        )
        assert decision.model_tier == ModelTier.ADVANCED


class TestRouteDecisionFields:
    """RouteDecision must carry through analyzer outputs unchanged."""

    def test_task_type_propagated(self):
        analysis = analyzer.analyze("What is RAM?")
        decision = engine.decide(analysis)
        assert decision.task_type == analysis.task_type

    def test_complexity_propagated(self):
        analysis = analyzer.analyze("What is RAM?")
        decision = engine.decide(analysis)
        assert decision.complexity == analysis.complexity

    def test_routing_method_is_policy(self):
        for query in [
            "What is TCP?",
            "Explain how HTTP works.",
            "Compare CNN, RNN and Transformers with mathematical reasoning.",
        ]:
            assert _decide(query).routing_method == "policy"

    def test_routing_reason_is_non_empty(self):
        for query in [
            "What is TCP?",
            "Explain how HTTP works.",
            "Prove the fundamental theorem of calculus.",
        ]:
            assert len(_decide(query).routing_reason) > 0

    def test_routing_reason_names_complexity(self):
        decision = _decide("What is RAM?")
        assert decision.complexity.value in decision.routing_reason

    def test_routing_reason_names_route(self):
        decision = _decide("What is RAM?")
        assert decision.selected_route.value in decision.routing_reason

    def test_routing_reason_names_task_type(self):
        decision = _decide("What is RAM?")
        assert decision.task_type.value in decision.routing_reason

    def test_routing_reason_identifies_method(self):
        decision = _decide("Explain how neural networks work.")
        assert "policy" in decision.routing_reason.lower()


class TestPolicyTableCompleteness:
    """Every Complexity enum value must have a policy entry."""

    def test_all_complexity_tiers_covered(self):
        for tier in Complexity:
            assert tier in _ROUTING_POLICY, (
                f"Complexity.{tier.name} has no entry in _ROUTING_POLICY"
            )

    def test_policy_values_are_valid_enums(self):
        for complexity, (route, tier) in _ROUTING_POLICY.items():
            assert isinstance(route, Route)
            assert isinstance(tier, ModelTier)


class TestRoutingEngineHealthCheck:
    def test_health_check_returns_true(self):
        assert engine.health_check() is True


class TestPolicyModularity:
    """
    The policy table is the single point of change for routing strategy.
    Verify that swapping an entry produces the expected new decision.
    """

    def test_custom_policy_subclass(self):
        from backend.router.decision_engine import _ROUTING_POLICY

        class CustomEngine(RoutingEngine):
            @staticmethod
            def _select_route(complexity):
                # Override: always route LOW to BALANCED for this test
                if complexity == Complexity.LOW:
                    return Route.BALANCED, ModelTier.INTERMEDIATE
                return _ROUTING_POLICY[complexity]

        custom = CustomEngine()
        analysis = analyzer.analyze("What is RAM?")          # LOW
        decision = custom.decide(analysis)
        assert decision.selected_route == Route.BALANCED
        assert decision.model_tier     == ModelTier.INTERMEDIATE


# ===========================================================================
# API integration tests – POST /route
# ===========================================================================


class TestRouteEndpointValidResponses:

    def test_returns_200_for_valid_query(self):
        resp = client.post("/route", json={"query": "What is RAM?"})
        assert resp.status_code == 200

    def test_response_has_all_required_fields(self):
        body = client.post("/route", json={"query": "What is RAM?"}).json()
        for field in (
            "task_type", "complexity", "selected_route",
            "model_tier", "routing_reason", "routing_method",
        ):
            assert field in body, f"Missing field: {field}"

    def test_low_query_routes_to_quick(self):
        body = client.post("/route", json={"query": "What is TCP?"}).json()
        assert body["selected_route"] == "quick"
        assert body["model_tier"]     == "lightweight"

    def test_medium_query_routes_to_balanced(self):
        body = client.post(
            "/route", json={"query": "Explain how neural networks work."}
        ).json()
        assert body["selected_route"] == "balanced"
        assert body["model_tier"]     == "intermediate"

    def test_high_query_routes_to_reasoning(self):
        body = client.post(
            "/route",
            json={"query": "Compare CNN, RNN and Transformers with mathematical reasoning."},
        ).json()
        assert body["selected_route"] == "reasoning"
        assert body["model_tier"]     == "advanced"

    def test_routing_method_is_policy_in_response(self):
        body = client.post("/route", json={"query": "What is RAM?"}).json()
        assert body["routing_method"] == "policy"

    def test_selected_route_is_valid_enum_value(self):
        valid = {r.value for r in Route}
        body  = client.post("/route", json={"query": "What is RAM?"}).json()
        assert body["selected_route"] in valid

    def test_model_tier_is_valid_enum_value(self):
        valid = {t.value for t in ModelTier}
        body  = client.post("/route", json={"query": "What is RAM?"}).json()
        assert body["model_tier"] in valid

    def test_complexity_is_valid_enum_value(self):
        valid = {c.value for c in Complexity}
        body  = client.post("/route", json={"query": "What is RAM?"}).json()
        assert body["complexity"] in valid

    def test_task_type_is_valid_enum_value(self):
        valid = {t.value for t in TaskType}
        body  = client.post("/route", json={"query": "What is RAM?"}).json()
        assert body["task_type"] in valid


class TestRouteEndpointInvalidInputs:

    def test_empty_query_returns_422(self):
        resp = client.post("/route", json={"query": ""})
        assert resp.status_code == 422

    def test_whitespace_query_returns_422(self):
        resp = client.post("/route", json={"query": "   "})
        assert resp.status_code == 422

    def test_missing_query_field_returns_422(self):
        resp = client.post("/route", json={})
        assert resp.status_code == 422

    def test_null_query_returns_422(self):
        resp = client.post("/route", json={"query": None})
        assert resp.status_code == 422


# ===========================================================================
# Health endpoint – routing_engine now live
# ===========================================================================


class TestHealthWithRoutingEngine:

    def test_routing_engine_reports_ok(self):
        body = client.get("/health").json()
        assert body["components"]["routing_engine"] == "ok"

    def test_query_analyzer_still_reports_ok(self):
        body = client.get("/health").json()
        assert body["components"]["query_analyzer"] == "ok"

    def test_unimplemented_components_still_not_ok(self):
        body = client.get("/health").json()
        assert body["components"]["provider_registry"] != "ok"
        assert body["components"]["cost_tracker"]      != "ok"
