"""
Tests for Phase 10 — Adaptive Routing Engine.

All tests use isolated temporary databases and fake providers.
No real Groq API calls. No live-database access. The user's
neuroroute.db is never read, written, or deleted.

Coverage:
- Cold start (no data → baseline kept)
- Insufficient candidate evidence
- Baseline performing well (no promotion)
- Candidate quality gate
- Margin gate
- Successful promotion
- No-downgrade protection (REASONING cannot promote)
- Missing feedback and pricing (never treated as zero)
- Mock/live isolation (mock rows excluded from statistics)
- Attempt-level attribution
- Database failure fallback
- Non-destructive schema migration
- End-to-end adaptive behavior via InferenceService
- Deterministic offline demonstration: history changes the route
"""

from __future__ import annotations

import os
import sqlite3
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from backend.db.repository import InferenceRepository, RepositoryError, new_request_id
from backend.providers.base import LLMProvider, ProviderResponse
from backend.providers.mock_provider import MockLLMProvider
from backend.router.adaptive_router import AdaptiveRouter, _rate
from backend.router.analyzer import QueryAnalyzer
from backend.router.decision_engine import RoutingEngine
from backend.schemas import (
    AnalyzeResponse,
    ChatResponse,
    Complexity,
    ModelTier,
    QueryFeatures,
    Route,
    RouteDecision,
    TaskType,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _tmp_repo(directory: str) -> InferenceRepository:
    repo = InferenceRepository(db_path=os.path.join(directory, "adaptive_test.db"))
    repo.init_schema()
    return repo


def _analysis(task_type: TaskType = TaskType.FACTUAL,
              complexity: Complexity = Complexity.LOW) -> AnalyzeResponse:
    return AnalyzeResponse(
        task_type=task_type,
        complexity=complexity,
        features=QueryFeatures(
            word_count=5, char_count=25, sentence_count=1,
            reasoning_keywords=0, coding_keywords=0, math_indicators=0,
            question_marks=1, has_code_block=False,
        ),
        analysis_method="heuristic",
        explanation="test",
    )


def _baseline_decision(route: Route, complexity: Complexity = Complexity.LOW) -> RouteDecision:
    tier = {
        Route.QUICK: ModelTier.LIGHTWEIGHT,
        Route.BALANCED: ModelTier.INTERMEDIATE,
        Route.REASONING: ModelTier.ADVANCED,
    }[route]
    return RouteDecision(
        task_type=TaskType.FACTUAL,
        complexity=complexity,
        selected_route=route,
        model_tier=tier,
        routing_reason="baseline policy",
        routing_method="policy",
    )


def _seed_observation(
    repo:     InferenceRepository,
    route:    str,
    quality_score: float,
    quality_status: str,
    task_type: str = "factual",
    complexity: str = "LOW",
    is_mock: bool = False,
    latency_ms: float = 50.0,
    cost_usd: float | None = None,
    error_category: str | None = None,
    age_days: int = 0,          # 0 = now; >0 = that many days in the past
    attempt_number: int = 1,
) -> str:
    """Insert one request + one attempt row directly via SQL."""
    rid = new_request_id()
    ts = f"datetime('now', '-{age_days} days')" if age_days else "datetime('now')"
    conn = sqlite3.connect(repo.db_path)
    conn.execute(
        f"""
        INSERT INTO requests (request_id, created_at, task_type, complexity,
            initial_route, final_route, provider, model_id, is_mock,
            provider_latency_ms, total_latency_ms, quality_score, quality_status,
            escalation_count, estimated_cost_usd)
        VALUES (?, {ts}, ?, ?, ?, ?, 'groq', 'm', ?,
                ?, ?, ?, ?, 0, ?)
        """,
        (rid, task_type, complexity, route, route, 1 if is_mock else 0,
         latency_ms, latency_ms, quality_score, quality_status, cost_usd),
    )
    conn.execute(
        f"""
        INSERT INTO attempts (request_id, attempt_number, route, model_id,
            quality_score, quality_status, latency_ms, estimated_cost_usd,
            error_category, prompt_tokens, completion_tokens, total_tokens)
        VALUES (?, ?, ?, 'm', ?, ?, ?, ?, ?, 100, 50, 150)
        """,
        (rid, attempt_number, route, quality_score, quality_status, latency_ms,
         cost_usd, error_category),
    )
    conn.commit()
    conn.close()
    return rid


def _seed_feedback(repo: InferenceRepository, request_id: str, rating: str) -> None:
    conn = sqlite3.connect(repo.db_path)
    conn.execute(
        "INSERT INTO feedback (request_id, created_at, rating) VALUES (?, datetime('now'), ?)",
        (request_id, rating),
    )
    conn.commit()
    conn.close()


def _router(repo, **kwargs) -> AdaptiveRouter:
    defaults = dict(
        min_samples=10,
        window_days=30,
        baseline_max_quality=0.60,
        candidate_min_quality=0.75,
        candidate_margin=0.10,
    )
    defaults.update(kwargs)
    return AdaptiveRouter(repository=repo, **defaults)


# ===========================================================================
# _rate helper
# ===========================================================================


class TestRateHelper:

    def test_none_stays_none(self):
        assert _rate(None) is None

    def test_float_passthrough(self):
        assert _rate(0.85) == 0.85

    def test_string_coerced(self):
        assert _rate("0.9") == 0.9

    def test_invalid_returns_none(self):
        assert _rate("not-a-number") is None


# ===========================================================================
# Cold start
# ===========================================================================


class TestColdStart:

    def test_empty_database_keeps_baseline(self, tmp_path):
        repo = _tmp_repo(str(tmp_path))
        r = _router(repo).adjust(
            _baseline_decision(Route.QUICK), _analysis()
        )
        assert r.applied is False
        assert r.adaptive_route == Route.QUICK
        assert "Cold start" in r.reason

    def test_fewer_than_min_samples_keeps_baseline(self, tmp_path):
        repo = _tmp_repo(str(tmp_path))
        for _ in range(5):   # 5 < 10
            _seed_observation(repo, "quick", 0.30, "fail")
        r = _router(repo).adjust(
            _baseline_decision(Route.QUICK), _analysis()
        )
        assert r.applied is False
        assert "Cold start" in r.reason


# ===========================================================================
# Insufficient candidate evidence
# ===========================================================================


class TestInsufficientEvidence:

    def test_candidate_below_min_samples(self, tmp_path):
        repo = _tmp_repo(str(tmp_path))
        # 12 baseline observations (above min), only 3 candidate
        for _ in range(12):
            _seed_observation(repo, "quick", 0.30, "fail")
        for _ in range(3):
            _seed_observation(repo, "balanced", 0.90, "pass")
        r = _router(repo).adjust(
            _baseline_decision(Route.QUICK), _analysis()
        )
        assert r.applied is False
        assert "Insufficient evidence" in r.reason

    def test_baseline_ok_candidate_missing(self, tmp_path):
        repo = _tmp_repo(str(tmp_path))
        for _ in range(15):
            _seed_observation(repo, "quick", 0.30, "fail")
        # No balanced observations at all
        r = _router(repo).adjust(
            _baseline_decision(Route.QUICK), _analysis()
        )
        assert r.applied is False
        assert "Insufficient evidence" in r.reason


# ===========================================================================
# Baseline performing well
# ===========================================================================


class TestBaselinePerformingWell:

    def test_high_baseline_pass_rate_no_promotion(self, tmp_path):
        repo = _tmp_repo(str(tmp_path))
        # Baseline passes 90% of the time
        for _ in range(12):
            _seed_observation(repo, "quick", 0.85, "pass")
        for _ in range(12):
            _seed_observation(repo, "balanced", 0.95, "pass")
        r = _router(repo).adjust(
            _baseline_decision(Route.QUICK), _analysis()
        )
        assert r.applied is False
        assert "performing well" in r.reason


# ===========================================================================
# Candidate quality and margin gates
# ===========================================================================


class TestCandidateGates:

    def test_candidate_quality_below_threshold(self, tmp_path):
        repo = _tmp_repo(str(tmp_path))
        # Baseline: 70% fail (poor)
        for _ in range(7): _seed_observation(repo, "quick", 0.20, "fail")
        for _ in range(3): _seed_observation(repo, "quick", 0.90, "pass")
        # Candidate: 60% pass — below 0.75 gate
        for _ in range(6): _seed_observation(repo, "balanced", 0.90, "pass")
        for _ in range(4): _seed_observation(repo, "balanced", 0.20, "fail")
        r = _router(repo).adjust(
            _baseline_decision(Route.QUICK), _analysis()
        )
        assert r.applied is False
        assert "below required" in r.reason

    def test_margin_below_threshold(self, tmp_path):
        """
        The margin gate can only fire with a custom margin threshold: with
        defaults (candidate_min 0.75, baseline_max 0.60), any candidate that
        passes the quality gate already exceeds the baseline by ≥ 0.15 > 0.10.
        Here: baseline 55% pass (poor), candidate 78% pass (above 0.75 gate),
        margin 0.23 < custom margin 0.30 → gate fires.
        """
        repo = _tmp_repo(str(tmp_path))
        # baseline: 6 pass / 10 → 60% pass rate (== baseline_max, not above it)
        for _ in range(6): _seed_observation(repo, "quick", 0.90, "pass")
        for _ in range(4): _seed_observation(repo, "quick", 0.20, "fail")
        # candidate: 8 pass / 10 → 80% pass rate (≥ 0.75 gate)
        for _ in range(8): _seed_observation(repo, "balanced", 0.90, "pass")
        for _ in range(2): _seed_observation(repo, "balanced", 0.20, "fail")
        # margin = 0.80 - 0.60 = 0.20 < custom threshold 0.30 → gate fires
        router = _router(repo, candidate_margin=0.30)
        r = router.adjust(
            _baseline_decision(Route.QUICK), _analysis()
        )
        assert r.applied is False
        assert "margin" in r.reason.lower()


# ===========================================================================
# Successful promotion
# ===========================================================================


class TestSuccessfulPromotion:

    def _seed(self, repo):
        """Baseline: 30% pass (poor). Candidate: 90% pass (strong)."""
        for _ in range(3): _seed_observation(repo, "quick", 0.90, "pass")
        for _ in range(7): _seed_observation(repo, "quick", 0.20, "fail")
        for _ in range(9): _seed_observation(repo, "balanced", 0.90, "pass")
        for _ in range(1): _seed_observation(repo, "balanced", 0.20, "fail")

    def test_promotion_quick_to_balanced(self, tmp_path):
        repo = _tmp_repo(str(tmp_path))
        self._seed(repo)
        r = _router(repo).adjust(
            _baseline_decision(Route.QUICK), _analysis()
        )
        assert r.applied is True
        assert r.adaptive_route == Route.BALANCED
        assert r.decision.selected_route == Route.BALANCED
        assert r.decision.routing_method == "adaptive"
        assert "promotion" in r.reason.lower()

    def test_promotion_balanced_to_reasoning(self, tmp_path):
        repo = _tmp_repo(str(tmp_path))
        for _ in range(3): _seed_observation(repo, "balanced", 0.90, "pass")
        for _ in range(7): _seed_observation(repo, "balanced", 0.20, "fail")
        for _ in range(9): _seed_observation(repo, "reasoning", 0.90, "pass")
        for _ in range(1): _seed_observation(repo, "reasoning", 0.20, "fail")
        r = _router(repo).adjust(
            _baseline_decision(Route.BALANCED), _analysis()
        )
        assert r.applied is True
        assert r.adaptive_route == Route.REASONING

    def test_promoted_decision_has_correct_tier(self, tmp_path):
        repo = _tmp_repo(str(tmp_path))
        self._seed(repo)
        r = _router(repo).adjust(
            _baseline_decision(Route.QUICK), _analysis()
        )
        assert r.decision.model_tier == ModelTier.INTERMEDIATE

    def test_sample_count_reported(self, tmp_path):
        repo = _tmp_repo(str(tmp_path))
        self._seed(repo)
        r = _router(repo).adjust(
            _baseline_decision(Route.QUICK), _analysis()
        )
        assert r.sample_count >= 10

    def test_statistics_included(self, tmp_path):
        repo = _tmp_repo(str(tmp_path))
        self._seed(repo)
        r = _router(repo).adjust(
            _baseline_decision(Route.QUICK), _analysis()
        )
        assert "quick" in r.statistics
        assert "balanced" in r.statistics


# ===========================================================================
# No-downgrade protection
# ===========================================================================


class TestNoDowngrade:

    def test_reasoning_cannot_promote(self, tmp_path):
        repo = _tmp_repo(str(tmp_path))
        # Even with terrible reasoning stats, no higher tier exists
        for _ in range(12): _seed_observation(repo, "reasoning", 0.20, "fail")
        r = _router(repo).adjust(
            _baseline_decision(Route.REASONING, Complexity.HIGH),
            _analysis(complexity=Complexity.HIGH),
        )
        assert r.applied is False
        assert r.adaptive_route == Route.REASONING
        assert "no promotion possible" in r.reason.lower() or "highest" in r.reason.lower()


# ===========================================================================
# Missing feedback and pricing
# ===========================================================================


class TestMissingDataNotZero:

    def test_promotion_without_any_feedback(self, tmp_path):
        """No feedback rows at all — promotion still allowed (feedback is advisory)."""
        repo = _tmp_repo(str(tmp_path))
        for _ in range(3): _seed_observation(repo, "quick", 0.90, "pass")
        for _ in range(7): _seed_observation(repo, "quick", 0.20, "fail")
        for _ in range(9): _seed_observation(repo, "balanced", 0.90, "pass")
        for _ in range(1): _seed_observation(repo, "balanced", 0.20, "fail")
        r = _router(repo).adjust(
            _baseline_decision(Route.QUICK), _analysis()
        )
        # No feedback → no veto
        assert r.applied is True

    def test_promotion_without_any_cost_data(self, tmp_path):
        """No cost on any attempt — promotion allowed (cost is advisory)."""
        repo = _tmp_repo(str(tmp_path))
        for _ in range(3): _seed_observation(repo, "quick", 0.90, "pass", cost_usd=None)
        for _ in range(7): _seed_observation(repo, "quick", 0.20, "fail", cost_usd=None)
        for _ in range(9): _seed_observation(repo, "balanced", 0.90, "pass", cost_usd=None)
        for _ in range(1): _seed_observation(repo, "balanced", 0.20, "fail", cost_usd=None)
        r = _router(repo).adjust(
            _baseline_decision(Route.QUICK), _analysis()
        )
        assert r.applied is True

    def test_extreme_cost_ratio_vetoes(self, tmp_path):
        """Candidate cost > 3× baseline cost blocks promotion."""
        repo = _tmp_repo(str(tmp_path))
        for _ in range(3): _seed_observation(repo, "quick", 0.90, "pass", cost_usd=0.00001)
        for _ in range(7): _seed_observation(repo, "quick", 0.20, "fail", cost_usd=0.00001)
        for _ in range(9): _seed_observation(repo, "balanced", 0.90, "pass", cost_usd=0.00100)
        for _ in range(1): _seed_observation(repo, "balanced", 0.20, "fail", cost_usd=0.00100)
        r = _router(repo).adjust(
            _baseline_decision(Route.QUICK), _analysis()
        )
        assert r.applied is False
        assert "cost" in r.reason.lower()

    def test_bad_candidate_feedback_vetoes(self, tmp_path):
        """Candidate helpful-rate materially worse than baseline blocks promotion."""
        repo = _tmp_repo(str(tmp_path))
        # Baseline poor quality but well-rated by users
        quick_ids = []
        for _ in range(3): quick_ids.append(_seed_observation(repo, "quick", 0.90, "pass"))
        for _ in range(7): quick_ids.append(_seed_observation(repo, "quick", 0.20, "fail"))
        # Candidate good quality but badly rated
        balanced_ids = []
        for _ in range(9): balanced_ids.append(_seed_observation(repo, "balanced", 0.90, "pass"))
        for _ in range(1): balanced_ids.append(_seed_observation(repo, "balanced", 0.20, "fail"))
        # Feedback: baseline mostly helpful, candidate mostly not
        for rid in quick_ids[:6]:
            _seed_feedback(repo, rid, "helpful")
        for rid in balanced_ids[:6]:
            _seed_feedback(repo, rid, "not_helpful")
        r = _router(repo).adjust(
            _baseline_decision(Route.QUICK), _analysis()
        )
        assert r.applied is False
        assert "feedback" in r.reason.lower()


# ===========================================================================
# Mock / live isolation
# ===========================================================================


class TestMockIsolation:

    def test_mock_rows_excluded_from_stats(self, tmp_path):
        """Mock observations must not count toward adaptive statistics."""
        repo = _tmp_repo(str(tmp_path))
        # 20 MOCK observations on quick (all good) — should be ignored
        for _ in range(20):
            _seed_observation(repo, "quick", 0.90, "pass", is_mock=True)
        # 15 MOCK observations on balanced
        for _ in range(15):
            _seed_observation(repo, "balanced", 0.90, "pass", is_mock=True)
        # With only mock data → cold start (no live observations)
        r = _router(repo).adjust(
            _baseline_decision(Route.QUICK), _analysis()
        )
        assert r.applied is False
        assert "Cold start" in r.reason

    def test_error_attempts_excluded(self, tmp_path):
        """Attempts with an error_category must not count as quality observations."""
        repo = _tmp_repo(str(tmp_path))
        for _ in range(12):
            _seed_observation(repo, "quick", 0.20, "fail", error_category="timeout_error")
        r = _router(repo).adjust(
            _baseline_decision(Route.QUICK), _analysis()
        )
        # All quick attempts were errors → no usable baseline data → cold start
        assert r.applied is False
        assert "Cold start" in r.reason


# ===========================================================================
# Attempt-level attribution
# ===========================================================================


class TestAttemptAttribution:

    def test_escalated_attempts_attributed_to_their_route(self, tmp_path):
        """
        A request that started on quick (fail) and escalated to balanced
        (pass) contributes ONE fail-attempt to quick's INITIAL statistics.
        The balanced attempt (attempt_number=2) is an ESCALATION attempt —
        a different query population — and is EXCLUDED from quality stats
        for the promotion comparison (reported separately).
        """
        repo = _tmp_repo(str(tmp_path))
        rid = new_request_id()
        conn = sqlite3.connect(repo.db_path)
        # Request-level: initial=quick, final=balanced, escalated
        conn.execute(
            """
            INSERT INTO requests (request_id, created_at, task_type, complexity,
                initial_route, final_route, provider, model_id, is_mock,
                quality_score, quality_status, escalation_count)
            VALUES (?, datetime('now'), 'factual', 'LOW',
                    'quick', 'balanced', 'groq', 'm', 0,
                    0.90, 'pass', 1)
            """,
            (rid,),
        )
        # Attempt 1 on quick: FAILED quality (INITIAL attempt)
        conn.execute(
            """
            INSERT INTO attempts (request_id, attempt_number, route, model_id,
                quality_score, quality_status, latency_ms, prompt_tokens,
                completion_tokens, total_tokens)
            VALUES (?, 1, 'quick', 'm', 0.30, 'fail', 40.0, 100, 50, 150)
            """,
            (rid,),
        )
        # Attempt 2 on balanced: PASSED quality (ESCALATION attempt)
        conn.execute(
            """
            INSERT INTO attempts (request_id, attempt_number, route, model_id,
                quality_score, quality_status, latency_ms, prompt_tokens,
                completion_tokens, total_tokens)
            VALUES (?, 2, 'balanced', 'm', 0.90, 'pass', 60.0, 100, 80, 180)
            """,
            (rid,),
        )
        conn.commit()
        conn.close()

        stats = repo.get_route_stats(task_type="factual", complexity="LOW")
        # quick's single INITIAL attempt was a FAIL → pass rate 0, not 1
        assert stats["quick"]["sample_count"] == 1
        assert stats["quick"]["quality_pass_rate"] == 0.0
        # The FINAL response passing does NOT credit quick (no attribution
        # of final quality to failed initial attempts).
        # balanced has NO initial attempts → excluded from quality stats
        # (its escalation attempt is a separate population).
        assert "balanced" not in stats or stats["balanced"].get("sample_count", 0) == 0

    def test_feedback_attributed_to_final_route_only(self, tmp_path):
        """Feedback on an escalated request counts toward the FINAL route."""
        repo = _tmp_repo(str(tmp_path))
        rid = new_request_id()
        conn = sqlite3.connect(repo.db_path)
        conn.execute(
            """
            INSERT INTO requests (request_id, created_at, task_type, complexity,
                initial_route, final_route, provider, model_id, is_mock,
                quality_score, quality_status, escalation_count)
            VALUES (?, datetime('now'), 'factual', 'LOW',
                    'quick', 'balanced', 'groq', 'm', 0, 0.90, 'pass', 1)
            """,
            (rid,),
        )
        conn.execute(
            "INSERT INTO attempts (request_id, attempt_number, route, quality_score, quality_status, latency_ms) "
            "VALUES (?, 1, 'quick', 0.30, 'fail', 40.0)", (rid,))
        conn.execute(
            "INSERT INTO attempts (request_id, attempt_number, route, quality_score, quality_status, latency_ms) "
            "VALUES (?, 2, 'balanced', 0.90, 'pass', 60.0)", (rid,))
        conn.execute(
            "INSERT INTO feedback (request_id, created_at, rating) VALUES (?, datetime('now'), 'helpful')",
            (rid,))
        conn.commit()
        conn.close()

        stats = repo.get_route_stats(task_type="factual", complexity="LOW")
        # Feedback joined to the FINAL route (balanced), not quick
        assert stats["balanced"].get("feedback_count") == 1
        assert stats["balanced"].get("helpful_rate") == 1.0
        assert (stats["quick"].get("feedback_count") or 0) == 0


# ===========================================================================
# Database failure fallback
# ===========================================================================


class TestDatabaseFailure:

    def test_repo_exception_returns_baseline(self, tmp_path):
        repo = _tmp_repo(str(tmp_path))
        # Corrupt the repository so get_route_stats raises
        broken = MagicMock(spec=InferenceRepository)
        broken.get_route_stats.side_effect = RepositoryError("db down")
        broken.health_check.return_value = False
        r = AdaptiveRouter(repository=broken).adjust(
            _baseline_decision(Route.QUICK), _analysis()
        )
        assert r.applied is False
        assert r.decision.selected_route == Route.QUICK
        assert "unavailable" in r.reason.lower()

    def test_health_check_false_when_repo_down(self):
        broken = MagicMock(spec=InferenceRepository)
        broken.health_check.return_value = False
        assert AdaptiveRouter(repository=broken).health_check() is False


# ===========================================================================
# Non-destructive schema migration
# ===========================================================================


class TestSchemaMigration:

    def test_migration_adds_columns_without_data_loss(self, tmp_path):
        """Legacy DB (Phase 9 schema) upgraded in place; rows preserved."""
        db = os.path.join(str(tmp_path), "legacy.db")
        # Create the LEGACY schema (Phase 9, no adaptive columns)
        conn = sqlite3.connect(db)
        conn.executescript("""
        CREATE TABLE requests (
            request_id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            task_type TEXT, complexity TEXT,
            classification_source TEXT,
            initial_route TEXT, final_route TEXT,
            provider TEXT, model_id TEXT,
            is_mock INTEGER NOT NULL,
            prompt_tokens INTEGER, completion_tokens INTEGER, total_tokens INTEGER,
            provider_latency_ms REAL, total_latency_ms REAL,
            quality_score REAL, quality_status TEXT,
            escalation_count INTEGER NOT NULL DEFAULT 0,
            escalation_reason TEXT,
            estimated_cost_usd REAL, cost_model_id TEXT,
            persistence_ok INTEGER NOT NULL DEFAULT 1
        );
        CREATE TABLE attempts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            request_id TEXT NOT NULL,
            attempt_number INTEGER NOT NULL,
            route TEXT, model_id TEXT,
            quality_score REAL, quality_status TEXT,
            prompt_tokens INTEGER, completion_tokens INTEGER, total_tokens INTEGER,
            latency_ms REAL, is_truncated INTEGER,
            error_category TEXT, estimated_cost_usd REAL
        );
        CREATE TABLE feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            request_id TEXT NOT NULL UNIQUE,
            created_at TEXT NOT NULL,
            rating TEXT NOT NULL
        );
        """)
        # Insert a legacy row
        conn.execute(
            "INSERT INTO requests (request_id, created_at, is_mock, escalation_count) "
            "VALUES ('legacy-1', datetime('now'), 0, 0)"
        )
        conn.commit()
        conn.close()

        # Run migration
        repo = InferenceRepository(db_path=db)
        repo.init_schema()

        # Legacy row preserved
        row = repo.get_request("legacy-1")
        assert row is not None
        # New columns present, NULL on the legacy row
        assert "baseline_route" in row
        assert row["baseline_route"] is None

    def test_migration_idempotent(self, tmp_path):
        repo = _tmp_repo(str(tmp_path))
        repo.init_schema()  # second run
        repo.init_schema()  # third run
        assert repo.health_check() is True


# ===========================================================================
# End-to-end via InferenceService
# ===========================================================================


class TestEndToEndAdaptive:
    """
    Full-pipeline test: the AdaptiveRouter changes the route used by
    InferenceService when history justifies promotion.
    """

    def _make_provider(self, routes_used: list):
        calls: list[str] = []

        def fake_generate(query, route):
            calls.append(route.value)
            return ProviderResponse(
                text=f"Answer about {query} with detail " * 3,
                provider="fake",
                is_mock=False,
                finish_reason="stop",
                is_truncated=False,
                prompt_tokens=100,
                completion_tokens=50,
                total_tokens=150,
                model_id="openai/gpt-oss-20b",
            )

        p = MagicMock(spec=LLMProvider)
        p.generate.side_effect = fake_generate
        p.health_check.return_value = True
        type(p).provider_id = property(lambda self: "fake")
        routes_used.append(calls)
        return p

    def test_history_changes_route_end_to_end(self, tmp_path):
        """
        Deterministic offline demonstration:
        Seed history where quick fails and balanced passes.
        Then run inference — the initial attempt should use BALANCED
        (promoted), not QUICK, with no query or classifier change.
        """
        from backend.inference import InferenceService
        from backend.db.cost_estimator import CostEstimator

        repo = _tmp_repo(str(tmp_path))
        # Seed: 30% quick pass, 90% balanced pass
        for _ in range(3): _seed_observation(repo, "quick", 0.90, "pass")
        for _ in range(7): _seed_observation(repo, "quick", 0.20, "fail")
        for _ in range(9): _seed_observation(repo, "balanced", 0.90, "pass")
        for _ in range(1): _seed_observation(repo, "balanced", 0.20, "fail")

        router = _router(repo)
        calls: list[str] = []
        provider = self._make_provider(calls)

        # Force baseline QUICK via a stub engine
        class _AlwaysQuickEngine:
            def decide(self, _):
                return _baseline_decision(Route.QUICK)

        from backend.router.quality_verifier import QualityVerifier
        svc = InferenceService.__new__(InferenceService)
        svc._analyzer           = QueryAnalyzer()
        svc._engine             = _AlwaysQuickEngine()
        svc._provider           = provider
        svc._verifier           = QualityVerifier(threshold=0.70)
        svc._repository         = repo
        svc._cost_estimator     = CostEstimator()
        svc._adaptive_router    = router
        svc._escalation_enabled = False   # isolate adaptive effect
        svc._max_escalations    = 0

        result = svc.run("What is RAM?")

        # The provider was called on BALANCED first (promoted), not quick
        assert calls[0][0] == "balanced", (
            f"Expected promoted route 'balanced' on first call, got {calls[0]}"
        )
        assert result.adaptive_applied is True
        assert result.baseline_route == "quick"
        assert result.adaptive_route == "balanced"
        assert result.initial_route == "balanced"   # promotion set the initial route
        assert result.selected_route == "balanced"

    def test_cold_start_uses_baseline_end_to_end(self, tmp_path):
        from backend.inference import InferenceService

        repo = _tmp_repo(str(tmp_path))   # empty — cold start
        router = _router(repo)
        calls: list[str] = []
        provider = self._make_provider(calls)

        class _AlwaysQuickEngine:
            def decide(self, _):
                return _baseline_decision(Route.QUICK)

        from backend.router.quality_verifier import QualityVerifier
        svc = InferenceService.__new__(InferenceService)
        svc._analyzer           = QueryAnalyzer()
        svc._engine             = _AlwaysQuickEngine()
        svc._provider           = provider
        svc._verifier           = QualityVerifier(threshold=0.70)
        svc._repository         = repo
        svc._cost_estimator     = None
        svc._adaptive_router    = router
        svc._escalation_enabled = False
        svc._max_escalations    = 0

        result = svc.run("What is RAM?")
        assert calls[0][0] == "quick"   # baseline used
        assert result.adaptive_applied is False
        assert result.baseline_route == "quick"

    def test_adaptive_metadata_persisted(self, tmp_path):
        from backend.inference import InferenceService

        repo = _tmp_repo(str(tmp_path))
        for _ in range(3): _seed_observation(repo, "quick", 0.90, "pass")
        for _ in range(7): _seed_observation(repo, "quick", 0.20, "fail")
        for _ in range(9): _seed_observation(repo, "balanced", 0.90, "pass")
        for _ in range(1): _seed_observation(repo, "balanced", 0.20, "fail")

        router = _router(repo)
        calls: list[str] = []
        provider = self._make_provider(calls)

        class _AlwaysQuickEngine:
            def decide(self, _):
                return _baseline_decision(Route.QUICK)

        from backend.router.quality_verifier import QualityVerifier
        svc = InferenceService.__new__(InferenceService)
        svc._analyzer           = QueryAnalyzer()
        svc._engine             = _AlwaysQuickEngine()
        svc._provider           = provider
        svc._verifier           = QualityVerifier(threshold=0.70)
        svc._repository         = repo
        svc._cost_estimator     = None
        svc._adaptive_router    = router
        svc._escalation_enabled = False
        svc._max_escalations    = 0

        result = svc.run("What is RAM?")
        # The promoted decision is persisted with adaptive fields
        row = repo.get_request(result.request_id)
        assert row is not None
        assert row["baseline_route"] == "quick"
        assert row["adaptive_route"] == "balanced"
        assert row["adaptive_applied"] == 1


# ===========================================================================
# API integration — /analytics/adaptive
# ===========================================================================


class TestAdaptiveAnalyticsEndpoint:

    def test_endpoint_returns_200(self, tmp_path):
        from backend.main import app, get_repository, get_inference_service
        from backend.inference import InferenceService

        repo = _tmp_repo(str(tmp_path))
        svc = InferenceService(provider=MockLLMProvider(), repository=repo)

        app.dependency_overrides[get_repository] = lambda: repo
        app.dependency_overrides[get_inference_service] = lambda: svc
        client = TestClient(app)
        try:
            resp = client.get("/analytics/adaptive")
            assert resp.status_code == 200
            body = resp.json()
            assert "cold_start" in body
            assert "promotion_count" in body
            assert "route_stats" in body
            assert "disclaimer" in body
        finally:
            app.dependency_overrides.clear()

    def test_health_has_adaptive_router(self, tmp_path):
        from backend.main import app, get_repository, get_inference_service
        from backend.inference import InferenceService

        repo = _tmp_repo(str(tmp_path))
        svc = InferenceService(provider=MockLLMProvider(), repository=repo)

        app.dependency_overrides[get_repository] = lambda: repo
        app.dependency_overrides[get_inference_service] = lambda: svc
        client = TestClient(app)
        try:
            body = client.get("/health").json()
            assert "adaptive_router" in body["components"]
        finally:
            app.dependency_overrides.clear()


# ===========================================================================
# Config — Phase 10 env vars
# ===========================================================================


class TestConfigPhase10:

    def test_defaults(self, monkeypatch):
        for var in ("ADAPTIVE_ROUTING_ENABLED", "ADAPTIVE_MIN_SAMPLES",
                    "ADAPTIVE_HISTORY_WINDOW"):
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setenv("LLM_PROVIDER", "mock")
        from backend.config import load_settings
        s = load_settings()
        assert s.adaptive_enabled is True
        assert s.adaptive_min_samples == 10
        assert s.adaptive_window_days == 30
        assert s.adaptive_baseline_max_quality == pytest.approx(0.60)
        assert s.adaptive_candidate_min_quality == pytest.approx(0.75)
        assert s.adaptive_candidate_margin == pytest.approx(0.10)

    def test_disable_adaptive(self, monkeypatch):
        monkeypatch.setenv("ADAPTIVE_ROUTING_ENABLED", "false")
        monkeypatch.setenv("LLM_PROVIDER", "mock")
        from backend.config import load_settings
        assert load_settings().adaptive_enabled is False

    def test_invalid_min_samples_raises(self, monkeypatch):
        monkeypatch.setenv("ADAPTIVE_MIN_SAMPLES", "0")
        monkeypatch.setenv("LLM_PROVIDER", "mock")
        from backend.config import load_settings
        with pytest.raises(ValueError, match="ADAPTIVE_MIN_SAMPLES"):
            load_settings()

    def test_invalid_window_raises(self, monkeypatch):
        monkeypatch.setenv("ADAPTIVE_HISTORY_WINDOW", "-5")
        monkeypatch.setenv("LLM_PROVIDER", "mock")
        from backend.config import load_settings
        with pytest.raises(ValueError, match="ADAPTIVE_HISTORY_WINDOW"):
            load_settings()

    def test_custom_thresholds(self, monkeypatch):
        monkeypatch.setenv("ADAPTIVE_BASELINE_MAX_QUALITY", "0.50")
        monkeypatch.setenv("ADAPTIVE_CANDIDATE_MIN_QUALITY", "0.85")
        monkeypatch.setenv("ADAPTIVE_CANDIDATE_MARGIN", "0.20")
        monkeypatch.setenv("LLM_PROVIDER", "mock")
        from backend.config import load_settings
        s = load_settings()
        assert s.adaptive_baseline_max_quality == pytest.approx(0.50)
        assert s.adaptive_candidate_min_quality == pytest.approx(0.85)
        assert s.adaptive_candidate_margin == pytest.approx(0.20)


# ===========================================================================
# Deterministic offline demonstration (simulated data, isolated DB)
# ===========================================================================


class TestOfflineDemonstration:
    """
    THE Phase 10 demonstration, fully offline.

    1. Cold start: route a query → baseline QUICK is used.
    2. Seed SIMULATED history (labelled, isolated temp DB, never live):
       quick fails 70%, balanced passes 90%.
    3. Route the SAME query again → adaptive promotes to BALANCED.
    4. No classifier retraining, no query change — only history changed.

    All seeded data lives in a temp database destroyed at test end.
    The live neuroroute.db is never touched.
    """

    def test_history_changes_routing_without_query_change(self, tmp_path):
        repo = _tmp_repo(str(tmp_path))
        router = _router(repo)
        baseline = _baseline_decision(Route.QUICK)
        analysis = _analysis()   # SAME analysis object both times

        # --- Before history: cold start, baseline kept ---
        before = router.adjust(baseline, analysis)
        assert before.applied is False
        assert before.adaptive_route == Route.QUICK

        # --- Seed SIMULATED history (clearly labelled as simulated) ---
        # quick: 3 pass / 7 fail = 30% pass rate (poor)
        for _ in range(3): _seed_observation(repo, "quick", 0.90, "pass")
        for _ in range(7): _seed_observation(repo, "quick", 0.20, "fail")
        # balanced: 9 pass / 1 fail = 90% pass rate (strong)
        for _ in range(9): _seed_observation(repo, "balanced", 0.90, "pass")
        for _ in range(1): _seed_observation(repo, "balanced", 0.20, "fail")

        # --- After history: SAME query → promoted to BALANCED ---
        after = router.adjust(baseline, analysis)
        assert after.applied is True
        assert after.adaptive_route == Route.BALANCED
        assert after.decision.selected_route == Route.BALANCED

        # The baseline decision object was NOT mutated
        assert baseline.selected_route == Route.QUICK

    def test_seeded_data_is_simulated_and_isolated(self, tmp_path):
        """The demonstration's temp DB must be distinct from any live DB."""
        repo = _tmp_repo(str(tmp_path))
        assert "adaptive_test.db" in repo.db_path
        assert "tmp" in repo.db_path.lower() or str(tmp_path) in repo.db_path
        # It is NOT the production database
        assert repo.db_path != "neuroroute.db"


# ===========================================================================
# PART A (Phase 11) — window filtering and separation verification
# ===========================================================================


class TestHistoricalWindowFilter:

    def test_old_records_excluded_by_window(self, tmp_path):
        """Records older than the window must not count toward statistics."""
        repo = _tmp_repo(str(tmp_path))
        # 12 recent (today) quick observations — poor quality
        for _ in range(3): _seed_observation(repo, "quick", 0.90, "pass", age_days=0)
        for _ in range(9): _seed_observation(repo, "quick", 0.20, "fail", age_days=0)
        # 12 OLD (40 days) balanced observations — excellent quality
        for _ in range(12): _seed_observation(repo, "balanced", 0.90, "pass", age_days=40)

        # Window of 30 days: the old balanced data is invisible.
        r = _router(repo, window_days=30).adjust(
            _baseline_decision(Route.QUICK), _analysis()
        )
        # Old balanced stats excluded → insufficient evidence for candidate
        assert r.applied is False
        assert "Insufficient evidence" in r.reason

    def test_recent_records_within_window_counted(self, tmp_path):
        """Records inside the window DO count."""
        repo = _tmp_repo(str(tmp_path))
        for _ in range(3): _seed_observation(repo, "quick", 0.90, "pass", age_days=5)
        for _ in range(7): _seed_observation(repo, "quick", 0.20, "fail", age_days=5)
        for _ in range(9): _seed_observation(repo, "balanced", 0.90, "pass", age_days=10)
        for _ in range(1): _seed_observation(repo, "balanced", 0.20, "fail", age_days=10)

        r = _router(repo, window_days=30).adjust(
            _baseline_decision(Route.QUICK), _analysis()
        )
        assert r.applied is True

    def test_narrow_window_excludes_recent_but_older_data(self, tmp_path):
        """A 7-day window excludes 10-day-old observations."""
        repo = _tmp_repo(str(tmp_path))
        for _ in range(3): _seed_observation(repo, "quick", 0.90, "pass", age_days=0)
        for _ in range(7): _seed_observation(repo, "quick", 0.20, "fail", age_days=0)
        # Candidate data is 10 days old — outside a 7-day window
        for _ in range(9): _seed_observation(repo, "balanced", 0.90, "pass", age_days=10)
        for _ in range(1): _seed_observation(repo, "balanced", 0.20, "fail", age_days=10)

        r = _router(repo, window_days=7).adjust(
            _baseline_decision(Route.QUICK), _analysis()
        )
        assert r.applied is False
        assert "Insufficient evidence" in r.reason


class TestInitialVsEscalationSeparation:

    def test_escalation_attempts_do_not_inflate_candidate_stats(self, tmp_path):
        """
        A candidate route must not look good purely because ESCALATION
        attempts (already-failed queries retried one tier up) passed on it.
        Here balanced has 10 PASSING observations — all escalation attempts
        (attempt_number=2) from queries that FAILED on quick.  The promotion
        comparison must see ZERO initial balanced observations → no promotion.
        """
        repo = _tmp_repo(str(tmp_path))
        # quick initial attempts: 30% pass (poor)
        for _ in range(3): _seed_observation(repo, "quick", 0.90, "pass")
        for _ in range(7): _seed_observation(repo, "quick", 0.20, "fail")
        # balanced "observations": all ESCALATION attempts of failed quick requests
        for i in range(10):
            rid = new_request_id()
            conn = sqlite3.connect(repo.db_path)
            conn.execute(
                "INSERT INTO requests (request_id, created_at, task_type, complexity, "
                "initial_route, final_route, is_mock, quality_score, quality_status, escalation_count) "
                "VALUES (?, datetime('now'), 'factual', 'LOW', 'quick', 'balanced', 0, 0.90, 'pass', 1)",
                (rid,))
            conn.execute(
                "INSERT INTO attempts (request_id, attempt_number, route, quality_score, "
                "quality_status, latency_ms) VALUES (?, 2, 'balanced', 0.90, 'pass', 60.0)",
                (rid,))
            conn.commit()
            conn.close()

        r = _router(repo).adjust(
            _baseline_decision(Route.QUICK), _analysis()
        )
        # Escalation attempts must NOT count as candidate evidence
        assert r.applied is False
        assert "Insufficient evidence" in r.reason

    def test_initial_attempts_are_the_promotion_evidence(self, tmp_path):
        """Only INITIAL balanced observations (attempt 1) justify promotion."""
        repo = _tmp_repo(str(tmp_path))
        for _ in range(3): _seed_observation(repo, "quick", 0.90, "pass")
        for _ in range(7): _seed_observation(repo, "quick", 0.20, "fail")
        # balanced INITIAL observations (requests that STARTED on balanced)
        for i in range(9):
            rid = new_request_id()
            conn = sqlite3.connect(repo.db_path)
            conn.execute(
                "INSERT INTO requests (request_id, created_at, task_type, complexity, "
                "initial_route, final_route, is_mock, quality_score, quality_status, escalation_count) "
                "VALUES (?, datetime('now'), 'factual', 'LOW', 'balanced', 'balanced', 0, 0.90, 'pass', 0)",
                (rid,))
            conn.execute(
                "INSERT INTO attempts (request_id, attempt_number, route, quality_score, "
                "quality_status, latency_ms) VALUES (?, 1, 'balanced', 0.90, 'pass', 60.0)",
                (rid,))
            conn.commit()
            conn.close()
        for i in range(1):
            rid = new_request_id()
            conn = sqlite3.connect(repo.db_path)
            conn.execute(
                "INSERT INTO requests (request_id, created_at, task_type, complexity, "
                "initial_route, final_route, is_mock, quality_score, quality_status, escalation_count) "
                "VALUES (?, datetime('now'), 'factual', 'LOW', 'balanced', 'balanced', 0, 0.20, 'fail', 0)",
                (rid,))
            conn.execute(
                "INSERT INTO attempts (request_id, attempt_number, route, quality_score, "
                "quality_status, latency_ms) VALUES (?, 1, 'balanced', 0.20, 'fail', 60.0)",
                (rid,))
            conn.commit()
            conn.close()

        r = _router(repo).adjust(
            _baseline_decision(Route.QUICK), _analysis()
        )
        assert r.applied is True


class TestLiveLearningIsolation:
    """
    PART A item 2: confirm mock records, error attempts and the offline
    demonstration's simulated records can never influence live learning.
    """

    def test_simulated_demo_records_cannot_reach_live_stats(self, tmp_path):
        """The offline demonstration uses is_mock=1 or temp DBs — never live."""
        # Simulated records marked is_mock=1 are excluded (covered in
        # TestMockIsolation).  The demonstration itself uses an isolated
        # temp database destroyed at test end — verified by design and
        # by TestOfflineDemonstration.test_seeded_data_is_simulated_and_isolated.
        # This test double-checks the combined guarantee:
        repo = _tmp_repo(str(tmp_path))
        for _ in range(20): _seed_observation(repo, "quick", 0.90, "pass", is_mock=True)
        for _ in range(20): _seed_observation(repo, "balanced", 0.90, "pass", is_mock=True)
        for _ in range(12): _seed_observation(repo, "quick", 0.20, "fail", is_mock=False)
        stats = repo.get_route_stats(task_type="factual", complexity="LOW")
        # Only the 12 live quick records counted
        assert stats["quick"]["sample_count"] == 12
        assert "balanced" not in stats  # all balanced were mock

    def test_safety_refusal_no_escalation_confirmed(self):
        """PART A item 3: safety refusals never trigger escalation.

        The authoritative tests live in TestRefusalPreventsEscalation
        (test_quality_verifier.py): five refusal texts, provider called
        exactly once, response preserved.  This placeholder test anchors
        the requirement in the Phase 11 verification suite.
        """
        from backend.router.quality_verifier import is_refusal_response
        from backend.inference import _NO_ESCALATE_PATTERNS, _is_non_escalatable_error
        from backend.providers.base import ProviderError
        # Refusal text in a normal response body
        assert is_refusal_response("I'm sorry, I cannot help with that.")
        # Provider-level safety errors are non-escalatable
        assert _is_non_escalatable_error(ProviderError("safety policy violation"))
        assert _is_non_escalatable_error(ProviderError("content_policy refusal"))
        assert _is_non_escalatable_error(ProviderError("rate limit reached"))
        assert _is_non_escalatable_error(ProviderError("authentication failed"))
