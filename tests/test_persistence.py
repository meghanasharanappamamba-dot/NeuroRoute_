"""
Tests for Phase 9 — SQLite persistence, cost estimation, analytics endpoints.

All tests use temporary isolated databases (tmp_path fixture).
The user's runtime neuroroute.db is never touched, read, or deleted.
No real Groq API calls are made.

Coverage:
- Schema initialisation (idempotent)
- InferenceRepository: save_request, save_feedback, get_history,
  get_analytics_summary, get_model_stats, health_check
- Duplicate feedback rejected (HTTP 409)
- Feedback for unknown request rejected (HTTP 404)
- CostEstimator: known model, unknown model, None tokens, mock provider
- Token aggregation never treats None as zero
- Persistence failure does not discard ChatResponse
- Config: DB_PATH and COST_TRACKING env vars
- API: /chat includes request_id and cost fields
- API: /analytics/summary, /analytics/history, /analytics/models, /feedback
- Concurrency: two threads write simultaneously without corruption
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Optional
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from backend.db.cost_estimator import CostEstimator, PRICING_DISCLAIMER
from backend.db.repository import (
    InferenceRepository,
    RepositoryError,
    _sanitise_error_category,
    new_request_id,
)
from backend.inference import InferenceService
from backend.providers.base import LLMProvider, ProviderError, ProviderResponse
from backend.providers.mock_provider import MockLLMProvider
from backend.schemas import (
    ChatResponse,
    Complexity,
    ModelTier,
    Route,
    TaskType,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_repo(tmp_path: Path) -> InferenceRepository:
    repo = InferenceRepository(db_path=str(tmp_path / "test.db"))
    repo.init_schema()
    return repo


def _minimal_chat_response(**overrides) -> ChatResponse:
    defaults = dict(
        query          = "test query",
        response       = "test response",
        task_type      = TaskType.FACTUAL,
        complexity     = Complexity.LOW,
        selected_route = Route.QUICK,
        model_tier     = ModelTier.LIGHTWEIGHT,
        routing_reason = "test",
        provider       = "mock",
        is_mock        = True,
        latency_ms     = 10.0,
        total_latency_ms = 15.0,
        quality_status = "skip",
        escalation_count = 0,
        attempt_history  = [{"attempt": 1, "route": "quick", "quality_status": "skip"}],
    )
    defaults.update(overrides)
    return ChatResponse(**defaults)


# ===========================================================================
# Schema initialisation
# ===========================================================================


class TestSchemaInit:

    def test_init_creates_database(self, tmp_path):
        repo = _make_repo(tmp_path)
        assert (tmp_path / "test.db").exists()

    def test_init_is_idempotent(self, tmp_path):
        repo = _make_repo(tmp_path)
        repo.init_schema()   # second call must not raise
        repo.init_schema()   # third call

    def test_health_check_true_after_init(self, tmp_path):
        assert _make_repo(tmp_path).health_check() is True

    def test_health_check_false_before_init(self, tmp_path):
        repo = InferenceRepository(db_path=str(tmp_path / "empty.db"))
        # File exists but schema is not created
        assert repo.health_check() is False


# ===========================================================================
# save_request
# ===========================================================================


class TestSaveRequest:

    def test_save_returns_request_id(self, tmp_path):
        repo = _make_repo(tmp_path)
        rid  = new_request_id()
        result = repo.save_request(rid, _minimal_chat_response())
        assert result == rid

    def test_saved_request_retrievable(self, tmp_path):
        repo = _make_repo(tmp_path)
        rid  = new_request_id()
        repo.save_request(rid, _minimal_chat_response())
        row = repo.get_request(rid)
        assert row is not None
        assert row["request_id"] == rid

    def test_saves_is_mock_flag(self, tmp_path):
        repo = _make_repo(tmp_path)
        rid  = new_request_id()
        repo.save_request(rid, _minimal_chat_response(is_mock=True))
        assert repo.get_request(rid)["is_mock"] == 1

    def test_saves_live_flag(self, tmp_path):
        repo = _make_repo(tmp_path)
        rid  = new_request_id()
        repo.save_request(
            rid,
            _minimal_chat_response(
                is_mock=False, provider="groq",
                model_id="openai/gpt-oss-20b",
                prompt_tokens=100, completion_tokens=50, total_tokens=150,
            ),
        )
        row = repo.get_request(rid)
        assert row["is_mock"] == 0
        assert row["total_tokens"] == 150

    def test_stores_quality_fields(self, tmp_path):
        repo = _make_repo(tmp_path)
        rid  = new_request_id()
        repo.save_request(
            rid,
            _minimal_chat_response(
                is_mock=False,
                quality_score=0.85, quality_status="pass",
            ),
        )
        row = repo.get_request(rid)
        assert abs(row["quality_score"] - 0.85) < 1e-6
        assert row["quality_status"] == "pass"

    def test_stores_escalation_count(self, tmp_path):
        repo = _make_repo(tmp_path)
        rid  = new_request_id()
        repo.save_request(
            rid,
            _minimal_chat_response(escalation_count=1, initial_route="quick", final_route="balanced"),
        )
        row = repo.get_request(rid)
        assert row["escalation_count"] == 1

    def test_stores_estimated_cost(self, tmp_path):
        repo = _make_repo(tmp_path)
        rid  = new_request_id()
        repo.save_request(rid, _minimal_chat_response(), estimated_cost_usd=0.000045)
        row = repo.get_request(rid)
        assert row["estimated_cost_usd"] is not None

    def test_none_tokens_stored_as_null(self, tmp_path):
        repo = _make_repo(tmp_path)
        rid  = new_request_id()
        repo.save_request(rid, _minimal_chat_response(total_tokens=None))
        row = repo.get_request(rid)
        assert row["total_tokens"] is None

    def test_missing_request_returns_none(self, tmp_path):
        repo = _make_repo(tmp_path)
        assert repo.get_request("does-not-exist") is None

    def test_saves_attempt_rows(self, tmp_path):
        import sqlite3
        repo = _make_repo(tmp_path)
        rid  = new_request_id()
        resp = _minimal_chat_response(
            attempt_history=[
                {"attempt": 1, "route": "quick", "quality_status": "fail",
                 "latency_ms": 20.0, "prompt_tokens": 10, "completion_tokens": 5,
                 "total_tokens": 15},
                {"attempt": 2, "route": "balanced", "quality_status": "pass",
                 "latency_ms": 30.0, "prompt_tokens": 12, "completion_tokens": 7,
                 "total_tokens": 19},
            ]
        )
        repo.save_request(rid, resp)
        conn = sqlite3.connect(str(tmp_path / "test.db"))
        rows = conn.execute(
            "SELECT * FROM attempts WHERE request_id=?", (rid,)
        ).fetchall()
        conn.close()
        assert len(rows) == 2


# ===========================================================================
# Feedback
# ===========================================================================


class TestFeedback:

    def test_save_helpful_rating(self, tmp_path):
        repo = _make_repo(tmp_path)
        rid  = new_request_id()
        repo.save_request(rid, _minimal_chat_response())
        repo.save_feedback(rid, "helpful")  # should not raise

    def test_save_not_helpful_rating(self, tmp_path):
        repo = _make_repo(tmp_path)
        rid  = new_request_id()
        repo.save_request(rid, _minimal_chat_response())
        repo.save_feedback(rid, "not_helpful")

    def test_duplicate_feedback_raises(self, tmp_path):
        repo = _make_repo(tmp_path)
        rid  = new_request_id()
        repo.save_request(rid, _minimal_chat_response())
        repo.save_feedback(rid, "helpful")
        with pytest.raises(RepositoryError, match="[Dd]uplicate"):
            repo.save_feedback(rid, "helpful")

    def test_feedback_for_unknown_request_raises(self, tmp_path):
        repo = _make_repo(tmp_path)
        with pytest.raises(RepositoryError, match="not found"):
            repo.save_feedback("non-existent-id", "helpful")

    def test_invalid_rating_raises(self, tmp_path):
        repo = _make_repo(tmp_path)
        rid  = new_request_id()
        repo.save_request(rid, _minimal_chat_response())
        with pytest.raises(RepositoryError):
            repo.save_feedback(rid, "great")   # invalid value

    def test_feedback_visible_in_history(self, tmp_path):
        repo = _make_repo(tmp_path)
        rid  = new_request_id()
        repo.save_request(rid, _minimal_chat_response())
        repo.save_feedback(rid, "helpful")
        rows = repo.get_history(limit=10)
        row  = next(r for r in rows if r["request_id"] == rid)
        assert row["rating"] == "helpful"


# ===========================================================================
# get_history
# ===========================================================================


class TestGetHistory:

    def _populate(self, repo, n: int, is_mock: bool = True) -> list[str]:
        ids = []
        for _ in range(n):
            rid = new_request_id()
            repo.save_request(rid, _minimal_chat_response(is_mock=is_mock))
            ids.append(rid)
        return ids

    def test_returns_newest_first(self, tmp_path):
        repo = _make_repo(tmp_path)
        ids  = self._populate(repo, 3)
        rows = repo.get_history(limit=10)
        returned_ids = [r["request_id"] for r in rows]
        # Newest (last inserted) should appear first
        assert returned_ids[0] == ids[-1]

    def test_limit_clamped_to_200(self, tmp_path):
        repo = _make_repo(tmp_path)
        self._populate(repo, 5)
        rows = repo.get_history(limit=999)
        assert len(rows) <= 200

    def test_limit_minimum_one(self, tmp_path):
        repo = _make_repo(tmp_path)
        self._populate(repo, 5)
        rows = repo.get_history(limit=0)   # clamped to 1
        assert len(rows) == 1

    def test_is_mock_filter_true(self, tmp_path):
        repo = _make_repo(tmp_path)
        self._populate(repo, 2, is_mock=True)
        self._populate(repo, 3, is_mock=False)
        rows = repo.get_history(is_mock=True)
        assert all(r["is_mock"] == 1 for r in rows)
        assert len(rows) == 2

    def test_is_mock_filter_false(self, tmp_path):
        repo = _make_repo(tmp_path)
        self._populate(repo, 2, is_mock=True)
        self._populate(repo, 3, is_mock=False)
        rows = repo.get_history(is_mock=False)
        assert all(r["is_mock"] == 0 for r in rows)
        assert len(rows) == 3

    def test_offset_paginates(self, tmp_path):
        repo = _make_repo(tmp_path)
        self._populate(repo, 5)
        page1 = {r["request_id"] for r in repo.get_history(limit=3, offset=0)}
        page2 = {r["request_id"] for r in repo.get_history(limit=3, offset=3)}
        assert len(page1 & page2) == 0   # no overlap


# ===========================================================================
# get_analytics_summary
# ===========================================================================


class TestAnalyticsSummary:

    def test_empty_db_returns_zero_total(self, tmp_path):
        repo = _make_repo(tmp_path)
        s = repo.get_analytics_summary()
        assert s["total_requests"] == 0

    def test_counts_requests(self, tmp_path):
        repo = _make_repo(tmp_path)
        for _ in range(3):
            repo.save_request(new_request_id(), _minimal_chat_response())
        s = repo.get_analytics_summary()
        assert s["total_requests"] == 3

    def test_missing_token_count(self, tmp_path):
        repo = _make_repo(tmp_path)
        repo.save_request(new_request_id(), _minimal_chat_response(total_tokens=None))
        repo.save_request(new_request_id(), _minimal_chat_response(total_tokens=100))
        s = repo.get_analytics_summary()
        assert s["missing_token_count"] == 1

    def test_route_distribution(self, tmp_path):
        repo = _make_repo(tmp_path)
        for route in (Route.QUICK, Route.QUICK, Route.BALANCED):
            rid = new_request_id()
            repo.save_request(
                rid,
                _minimal_chat_response(
                    selected_route=route,
                    final_route=route.value,
                ),
            )
        s = repo.get_analytics_summary()
        dist = s["route_distribution"]
        assert dist.get("quick", 0) == 2
        assert dist.get("balanced", 0) == 1

    def test_is_mock_filter(self, tmp_path):
        repo = _make_repo(tmp_path)
        repo.save_request(new_request_id(), _minimal_chat_response(is_mock=True))
        repo.save_request(new_request_id(), _minimal_chat_response(is_mock=True))
        repo.save_request(new_request_id(), _minimal_chat_response(is_mock=False))
        assert repo.get_analytics_summary(is_mock=True)["total_requests"]  == 2
        assert repo.get_analytics_summary(is_mock=False)["total_requests"] == 1

    def test_priced_request_count(self, tmp_path):
        repo = _make_repo(tmp_path)
        repo.save_request(new_request_id(), _minimal_chat_response(), estimated_cost_usd=0.001)
        repo.save_request(new_request_id(), _minimal_chat_response(), estimated_cost_usd=None)
        s = repo.get_analytics_summary()
        assert s["priced_request_count"] == 1


# ===========================================================================
# CostEstimator
# ===========================================================================


class TestCostEstimator:

    def test_known_model_returns_float(self):
        est  = CostEstimator()
        cost = est.estimate_cost("openai/gpt-oss-20b", prompt_tokens=1000, completion_tokens=500)
        assert isinstance(cost, float)
        assert cost > 0

    def test_unknown_model_returns_none(self):
        est  = CostEstimator()
        cost = est.estimate_cost("some/unknown-model", prompt_tokens=100, completion_tokens=50)
        assert cost is None

    def test_none_tokens_returns_none(self):
        est  = CostEstimator()
        assert est.estimate_cost("openai/gpt-oss-20b", None, 50)   is None
        assert est.estimate_cost("openai/gpt-oss-20b", 100, None)  is None
        assert est.estimate_cost("openai/gpt-oss-20b", None, None) is None

    def test_none_model_returns_none(self):
        est  = CostEstimator()
        assert est.estimate_cost(None, 100, 50) is None

    def test_disclaimer_is_non_empty(self):
        assert "ESTIMATE" in CostEstimator.disclaimer()

    def test_known_models_list(self):
        est = CostEstimator()
        assert len(est.known_models()) >= 1   # at least gpt-oss-20b
        assert "openai/gpt-oss-20b" in est.known_models()

    def test_estimate_for_attempts_sums_known(self):
        est = CostEstimator()
        attempts = [
            {"model_id": "openai/gpt-oss-20b", "prompt_tokens": 1000, "completion_tokens": 500},
            {"model_id": "openai/gpt-oss-20b", "prompt_tokens": 2000, "completion_tokens": 800},
        ]
        total, mid = est.estimate_cost_for_attempts(attempts)
        assert isinstance(total, float)
        assert total > 0
        assert mid == "openai/gpt-oss-20b"

    def test_estimate_for_attempts_all_unknown_returns_none(self):
        est = CostEstimator()
        attempts = [
            {"model_id": "unknown-model", "prompt_tokens": 100, "completion_tokens": 50},
        ]
        total, mid = est.estimate_cost_for_attempts(attempts)
        assert total is None
        assert mid   is None

    def test_estimate_for_attempts_empty_returns_none(self):
        est = CostEstimator()
        total, mid = est.estimate_cost_for_attempts([])
        assert total is None
        assert mid   is None

    def test_mock_inference_has_no_cost(self):
        """Mock responses must not accumulate estimated cost."""
        est = CostEstimator()
        # Mocks never provide model_id or tokens
        total, mid = est.estimate_cost_for_attempts([
            {"model_id": None, "prompt_tokens": None, "completion_tokens": None}
        ])
        assert total is None


# ===========================================================================
# Persistence failure does not discard response
# ===========================================================================


class TestPersistenceFailureSafe:

    def test_response_returned_even_when_db_fails(self, tmp_path):
        """Persistence failure must not suppress the ChatResponse."""
        from backend.db.repository import RepositoryError
        from unittest.mock import MagicMock

        bad_repo = MagicMock(spec=InferenceRepository)
        bad_repo.save_request.side_effect = RepositoryError("forced failure")
        bad_repo.health_check.return_value = False

        svc = InferenceService(
            provider       = MockLLMProvider(),
            repository     = bad_repo,
            cost_estimator = CostEstimator(),
        )
        result = svc.run("What is RAM?")
        # Response must be returned regardless of persistence outcome
        assert result.response
        assert result.request_id is not None
        assert result.persistence_ok is False

    def test_persistence_ok_true_on_success(self, tmp_path):
        repo = _make_repo(tmp_path)
        svc  = InferenceService(
            provider       = MockLLMProvider(),
            repository     = repo,
            cost_estimator = CostEstimator(),
        )
        result = svc.run("What is RAM?")
        # Mock provider skips cost (None for mock), but persistence should succeed
        assert result.persistence_ok is True
        assert result.request_id is not None

    def test_request_id_always_assigned(self):
        svc    = InferenceService(provider=MockLLMProvider())
        result = svc.run("What is RAM?")
        assert result.request_id is not None
        assert len(result.request_id) == 36   # UUID4 format


# ===========================================================================
# Sanitise error category
# ===========================================================================


class TestSanitiseErrorCategory:

    def test_auth_error(self):
        assert _sanitise_error_category("Groq authentication failed.") == "authentication_error"

    def test_rate_limit(self):
        assert _sanitise_error_category("Groq rate limit reached.") == "rate_limit_error"

    def test_timeout(self):
        assert _sanitise_error_category("Request timed out after 30s.") == "timeout_error"

    def test_model_not_found(self):
        assert _sanitise_error_category("Model 'x' was not found.") == "model_not_found"

    def test_connection(self):
        assert _sanitise_error_category("Could not connect to API.") == "connection_error"

    def test_safety_refusal(self):
        assert _sanitise_error_category("Safety policy violation.") == "safety_refusal"

    def test_generic(self):
        assert _sanitise_error_category("Something weird happened.") == "provider_error"

    def test_none_returns_none(self):
        assert _sanitise_error_category(None) is None

    def test_empty_returns_none(self):
        assert _sanitise_error_category("") is None


# ===========================================================================
# Config – Phase 9 env vars
# ===========================================================================


class TestConfigPhase9:

    def test_default_db_path(self, monkeypatch):
        monkeypatch.delenv("DB_PATH", raising=False)
        monkeypatch.setenv("LLM_PROVIDER", "mock")
        from backend.config import load_settings
        s = load_settings()
        assert s.db_path == "neuroroute.db"

    def test_custom_db_path(self, monkeypatch):
        monkeypatch.setenv("DB_PATH", "/tmp/mydb.db")
        monkeypatch.setenv("LLM_PROVIDER", "mock")
        from backend.config import load_settings
        assert load_settings().db_path == "/tmp/mydb.db"

    def test_cost_tracking_default_true(self, monkeypatch):
        monkeypatch.delenv("COST_TRACKING", raising=False)
        monkeypatch.setenv("LLM_PROVIDER", "mock")
        from backend.config import load_settings
        assert load_settings().cost_tracking is True

    def test_cost_tracking_disabled(self, monkeypatch):
        monkeypatch.setenv("COST_TRACKING", "false")
        monkeypatch.setenv("LLM_PROVIDER", "mock")
        from backend.config import load_settings
        assert load_settings().cost_tracking is False


# ===========================================================================
# Concurrency — two threads, one database
# ===========================================================================


class TestConcurrency:

    def test_concurrent_saves_no_corruption(self, tmp_path):
        repo = _make_repo(tmp_path)
        errors: list[Exception] = []

        def writer():
            try:
                for _ in range(10):
                    repo.save_request(new_request_id(), _minimal_chat_response())
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=writer) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors, f"Concurrent writes produced errors: {errors}"
        s = repo.get_analytics_summary()
        assert s["total_requests"] == 40


# ===========================================================================
# API /chat – Phase 9 fields
# ===========================================================================


@pytest.fixture()
def p9_client(tmp_path):
    """
    TestClient whose InferenceService is backed by MockLLMProvider,
    a real temporary repository, and a CostEstimator.
    """
    from backend.main import app, get_inference_service, get_repository
    repo = InferenceRepository(db_path=str(tmp_path / "test_api.db"))
    repo.init_schema()
    svc = InferenceService(
        provider       = MockLLMProvider(),
        repository     = repo,
        cost_estimator = CostEstimator(),
    )
    app.dependency_overrides[get_inference_service] = lambda: svc
    app.dependency_overrides[get_repository]        = lambda: repo
    yield TestClient(app), repo
    app.dependency_overrides.clear()


class TestChatEndpointPhase9:

    def test_chat_has_request_id(self, p9_client):
        client, _ = p9_client
        body = client.post("/chat", json={"query": "What is RAM?"}).json()
        assert "request_id" in body
        assert body["request_id"] is not None

    def test_chat_has_persistence_ok(self, p9_client):
        client, _ = p9_client
        body = client.post("/chat", json={"query": "What is RAM?"}).json()
        assert "persistence_ok" in body
        assert body["persistence_ok"] is True

    def test_chat_estimated_cost_none_for_mock(self, p9_client):
        """Mock provider has no token data → cost must be None, not fabricated."""
        client, _ = p9_client
        body = client.post("/chat", json={"query": "What is RAM?"}).json()
        # Mock provider returns no tokens; cost should be None
        assert body["estimated_cost_usd"] is None

    def test_chat_all_phase9_fields_present(self, p9_client):
        client, _ = p9_client
        body = client.post("/chat", json={"query": "What is RAM?"}).json()
        for f in ("request_id", "estimated_cost_usd", "cost_model_id", "persistence_ok"):
            assert f in body, f"Missing Phase 9 field: {f}"

    def test_all_prior_fields_still_present(self, p9_client):
        client, _ = p9_client
        body = client.post("/chat", json={"query": "What is RAM?"}).json()
        for f in ("query", "response", "task_type", "complexity",
                  "selected_route", "latency_ms", "quality_status"):
            assert f in body


class TestAnalyticsEndpoints:

    def test_summary_returns_200(self, p9_client):
        client, _ = p9_client
        resp = client.get("/analytics/summary")
        assert resp.status_code == 200

    def test_summary_has_required_keys(self, p9_client):
        client, _ = p9_client
        body = client.get("/analytics/summary").json()
        for key in ("total_requests", "route_distribution",
                    "missing_token_count", "cost_disclaimer"):
            assert key in body, f"Missing key: {key}"

    def test_summary_total_increases_after_chat(self, p9_client):
        client, _ = p9_client
        before = client.get("/analytics/summary").json()["total_requests"]
        client.post("/chat", json={"query": "What is RAM?"})
        after  = client.get("/analytics/summary").json()["total_requests"]
        assert after == before + 1

    def test_history_returns_200(self, p9_client):
        client, _ = p9_client
        assert client.get("/analytics/history").status_code == 200

    def test_history_pagination(self, p9_client):
        client, _ = p9_client
        for _ in range(5):
            client.post("/chat", json={"query": "What is RAM?"})
        p1 = client.get("/analytics/history?limit=3&offset=0").json()
        p2 = client.get("/analytics/history?limit=3&offset=3").json()
        assert p1["count"] == 3
        ids1 = {r["request_id"] for r in p1["rows"]}
        ids2 = {r["request_id"] for r in p2["rows"]}
        assert len(ids1 & ids2) == 0

    def test_history_limit_bound(self, p9_client):
        client, _ = p9_client
        resp = client.get("/analytics/history?limit=999")
        assert resp.status_code == 422   # FastAPI validates ge/le

    def test_models_returns_200(self, p9_client):
        client, _ = p9_client
        assert client.get("/analytics/models").status_code == 200

    def test_feedback_helpful_200(self, p9_client):
        client, _ = p9_client
        body = client.post("/chat", json={"query": "What is RAM?"}).json()
        rid  = body["request_id"]
        resp = client.post("/feedback", json={"request_id": rid, "rating": "helpful"})
        assert resp.status_code == 200
        assert resp.json()["saved"] is True

    def test_feedback_duplicate_409(self, p9_client):
        client, _ = p9_client
        body = client.post("/chat", json={"query": "What is RAM?"}).json()
        rid  = body["request_id"]
        client.post("/feedback", json={"request_id": rid, "rating": "helpful"})
        resp2 = client.post("/feedback", json={"request_id": rid, "rating": "helpful"})
        assert resp2.status_code == 409

    def test_feedback_unknown_request_404(self, p9_client):
        client, _ = p9_client
        resp = client.post("/feedback",
                           json={"request_id": "00000000-0000-0000-0000-000000000000",
                                 "rating": "helpful"})
        assert resp.status_code == 404

    def test_feedback_invalid_rating_422(self, p9_client):
        client, _ = p9_client
        body = client.post("/chat", json={"query": "What is RAM?"}).json()
        resp = client.post("/feedback",
                           json={"request_id": body["request_id"], "rating": "great"})
        assert resp.status_code == 422

    def test_health_includes_persistence(self, p9_client):
        client, _ = p9_client
        body = client.get("/health").json()
        assert "persistence" in body["components"]

    def test_health_persistence_ok(self, p9_client):
        client, _ = p9_client
        val = client.get("/health").json()["components"]["persistence"]
        assert val.startswith("ok")

    def test_health_cost_tracker_ok(self, p9_client):
        client, _ = p9_client
        val = client.get("/health").json()["components"]["cost_tracker"]
        assert val.startswith("ok")
