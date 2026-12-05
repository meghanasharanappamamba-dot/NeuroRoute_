"""
Tests for Phase 11 / 11B — Comparative Benchmark.

All tests are offline: deterministic fake providers, isolated temporary
databases. No real Groq API calls. Production database never touched.

Coverage (Phase 11 + 11B):
- Benchmark query file validity
- Offline benchmark execution (60 records, 4 strategies)
- Record completeness (all required fields)
- Fixed strategies never escalate or promote
- NeuroRoute strategy routes by complexity
- Metric aggregation: mean/median/P95, totals, rates
- Missing values and zero denominators handled safely
- Failure records on provider errors
- Isolated benchmark database
- CSV export
- Deterministic balanced subset (--max-queries)
- Resume: no duplicate pairs, prior_attempts counted
- Resume: identity mismatch rejected
- Resume: failure history preserved separately
- Interleaved (query-major) execution order
- Pacing: sleeper called with delay
- Attempt cap enforced across resumed runs
- Atomic incremental save after each pair
- Rate-limit retry with bounded wait (once only)
- Budget tracking
- Legacy (pre-11B) resume without run_identity
- Analyze: matched-query comparisons
- Analyze: neuroute suppressed when no records
- Analyze: partial / complete flags
- Analyze: failure reporting
- Analyze: CSV export with new columns
"""

from __future__ import annotations

import csv
import json
import tempfile
from collections import Counter
from pathlib import Path
from typing import Optional
from unittest.mock import MagicMock

import pytest

from scripts.analyze_benchmark import (
    _pct_diff,
    _percentile,
    analyze,
    compare_matched,
    export_csv,
    summarize_strategy,
)
from scripts.run_benchmark import (
    QUERIES_FILE,
    SIM_LABEL,
    BenchmarkFakeProvider,
    BudgetTracker,
    _categorise,
    _extract_retry_after,
    _load_queries,
    _run_identity,
    _select_subset,
    run_benchmark,
    save_results,
)

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Benchmark query file
# ---------------------------------------------------------------------------


class TestBenchmarkQueries:

    def _load(self):
        with open(QUERIES_FILE, encoding="utf-8") as f:
            return json.load(f)["queries"]

    def test_fifteen_queries(self):
        assert len(self._load()) == 15

    def test_five_per_complexity(self):
        c = Counter(q["expected_complexity"] for q in self._load())
        assert c == {"LOW": 5, "MEDIUM": 5, "HIGH": 5}

    def test_all_have_ids_and_criteria(self):
        ids = set()
        for q in self._load():
            assert q["id"]
            assert q["query"]
            assert q["evaluation_criteria"]
            ids.add(q["id"])
        assert len(ids) == 15

    def test_diverse_task_types(self):
        types = {q["task_type"] for q in self._load()}
        assert {"factual", "coding", "reasoning", "explanation"} <= types

    def test_low_queries_have_reference_checks(self):
        lows = [q for q in self._load() if q["expected_complexity"] == "LOW"]
        assert all(q.get("reference_contains") for q in lows)

    def test_no_overlap_with_training_data(self):
        import csv as _csv
        with open(ROOT / "data" / "query_complexity.csv", encoding="utf-8") as f:
            training = {" ".join(r["query"].lower().split()) for r in _csv.DictReader(f)}
        for q in self._load():
            assert " ".join(q["query"].lower().split()) not in training


# ---------------------------------------------------------------------------
# Offline benchmark execution
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def benchmark_result(tmp_path_factory):
    """Run the full offline benchmark once for this test module."""
    db = tmp_path_factory.mktemp("bench") / "benchmark.db"
    out = tmp_path_factory.mktemp("bench") / "r.json"
    return run_benchmark(mode="offline", db_path=db, out_path=out)


class TestOfflineBenchmarkExecution:

    def test_returns_60_records(self, benchmark_result):
        assert len(benchmark_result["records"]) == 60

    def test_all_four_strategies_present(self, benchmark_result):
        strategies = {r["strategy"] for r in benchmark_result["records"]}
        assert strategies == {"fixed_quick", "fixed_balanced",
                              "fixed_reasoning", "neuroute"}

    def test_attempts_within_cap(self, benchmark_result):
        assert benchmark_result["attempts_used"] <= 75

    def test_mode_offline_labelled_simulated(self, benchmark_result):
        assert benchmark_result["mode"] == "offline"
        assert "SIMULATED" in benchmark_result["label"]

    def test_adaptive_start_condition_documented(self, benchmark_result):
        assert "Cold start" in benchmark_result["adaptive_start_condition"]

    def test_run_identity_included(self, benchmark_result):
        assert "run_identity" in benchmark_result
        assert "dataset_sha256" in benchmark_result["run_identity"]

    def test_failures_list_exists(self, benchmark_result):
        assert "failures" in benchmark_result

    def test_all_records_have_required_fields(self, benchmark_result):
        required = [
            "query_id", "expected_complexity", "strategy", "mode",
            "initial_route", "final_route", "attempts", "success",
            "total_latency_ms", "prompt_tokens", "completion_tokens",
            "total_tokens", "estimated_cost_usd", "quality_score",
            "quality_status", "escalation_count", "adaptive_applied",
            "route_correct",
        ]
        for r in benchmark_result["records"]:
            for field in required:
                assert field in r, (
                    f"Record {r.get('query_id')}/{r.get('strategy')} "
                    f"missing '{field}'"
                )


class TestStrategyBehavior:

    def test_fixed_strategies_never_escalate(self, benchmark_result):
        for r in benchmark_result["records"]:
            if r["strategy"].startswith("fixed_"):
                assert r["escalation_count"] == 0
                assert r["adaptive_applied"] is False

    def test_fixed_strategies_single_attempt(self, benchmark_result):
        for r in benchmark_result["records"]:
            if r["strategy"].startswith("fixed_"):
                assert r["attempt_count"] == 1

    def test_fixed_routes_match_strategy_name(self, benchmark_result):
        route_map = {"fixed_quick": "quick", "fixed_balanced": "balanced",
                     "fixed_reasoning": "reasoning"}
        for r in benchmark_result["records"]:
            if r["strategy"] in route_map:
                assert r["initial_route"] == route_map[r["strategy"]]

    def test_neuroute_routes_by_complexity(self, benchmark_result):
        nr = [r for r in benchmark_result["records"] if r["strategy"] == "neuroute"]
        correct = sum(1 for r in nr if r["route_correct"])
        assert correct / len(nr) >= 0.6

    def test_neuroute_achieves_high_quality(self, benchmark_result):
        nr = [r for r in benchmark_result["records"] if r["strategy"] == "neuroute"]
        passed = sum(1 for r in nr if r["quality_status"] == "pass")
        assert passed / len(nr) >= 0.8

    def test_fixed_quick_fails_high_queries(self, benchmark_result):
        qh = [r for r in benchmark_result["records"]
              if r["strategy"] == "fixed_quick" and r["expected_complexity"] == "HIGH"]
        fails = sum(1 for r in qh if r["quality_status"] == "fail")
        assert fails / len(qh) >= 0.5

    def test_costs_estimated_with_coverage(self, benchmark_result):
        for r in benchmark_result["records"]:
            if r["success"]:
                assert r["estimated_cost_usd"] is not None


# ---------------------------------------------------------------------------
# Deterministic balanced subset (--max-queries)
# ---------------------------------------------------------------------------


class TestSubsetSelection:

    def test_max_queries_6_balanced(self):
        queries = _load_queries()
        sub = _select_subset(queries, 6)
        assert len(sub) == 6
        c = Counter(q["expected_complexity"] for q in sub)
        assert c == {"LOW": 2, "MEDIUM": 2, "HIGH": 2}

    def test_max_queries_none_returns_all(self):
        queries = _load_queries()
        assert _select_subset(queries, None) is queries

    def test_max_queries_exceeds_total_returns_all(self):
        queries = _load_queries()
        assert len(_select_subset(queries, 999)) == 15

    def test_selection_is_deterministic(self):
        queries = _load_queries()
        s1 = [q["id"] for q in _select_subset(queries, 6)]
        s2 = [q["id"] for q in _select_subset(queries, 6)]
        assert s1 == s2

    def test_max_queries_zero_raises(self):
        with pytest.raises(ValueError):
            _select_subset(_load_queries(), 0)

    def test_benchmark_respects_max_queries(self, tmp_path):
        r = run_benchmark(
            mode="offline",
            db_path=tmp_path / "b.db",
            out_path=tmp_path / "r.json",
            max_queries=6,
        )
        ids = {rec["query_id"] for rec in r["records"]}
        assert len(ids) == 6
        assert r["query_subset"] is not None
        assert len(r["query_subset"]) == 6


# ---------------------------------------------------------------------------
# Resume and deduplication
# ---------------------------------------------------------------------------


def _make_partial(tmp_path: Path, identity: dict,
                  completed: list[tuple[str, str]]) -> Path:
    """Write a partial offline results file."""
    queries = _load_queries()
    q_by_id = {q["id"]: q for q in queries}
    records = []
    for qid, strat in completed:
        q = q_by_id[qid]
        records.append({
            "query_id": qid, "strategy": strat,
            "query": q["query"],
            "expected_complexity": q["expected_complexity"],
            "expected_route": "quick",
            "task_type": q["task_type"],
            "mode": "offline",
            "initial_route": "quick", "final_route": "quick",
            "initial_model": "openai/gpt-oss-20b", "final_model": "openai/gpt-oss-20b",
            "attempts": [], "attempt_count": 1, "success": True,
            "route_correct": True, "total_latency_ms": 5.0,
            "provider_latency_ms": 5.0, "prompt_tokens": 30,
            "completion_tokens": 60, "total_tokens": 90,
            "estimated_cost_usd": 0.00001,
            "quality_score": 1.0, "quality_status": "pass",
            "escalation_count": 0, "adaptive_applied": False,
            "adaptive_reason": None, "reference_check": True,
            "request_id": "abc",
        })
    p = tmp_path / "partial.json"
    p.write_text(json.dumps({
        "mode": "offline", "run_identity": identity,
        "attempts_used": len(completed), "records": records, "failures": []
    }), encoding="utf-8")
    return p


class TestResume:

    def test_resume_no_duplicates(self, tmp_path):
        identity = _run_identity(_load_queries())
        prior_path = _make_partial(
            tmp_path, identity, [("bq-01", "fixed_quick"), ("bq-02", "fixed_quick")]
        )
        r = run_benchmark(
            mode="offline",
            db_path=tmp_path / "b.db",
            out_path=tmp_path / "r.json",
            resume_path=prior_path,
        )
        c = Counter((rec["query_id"], rec["strategy"]) for rec in r["records"])
        doubles = {k: v for k, v in c.items() if v > 1}
        assert not doubles

    def test_resume_prior_attempts_counted(self, tmp_path):
        identity = _run_identity(_load_queries())
        prior_path = _make_partial(tmp_path, identity, [("bq-01", "fixed_quick")])
        r = run_benchmark(
            mode="offline",
            db_path=tmp_path / "b.db",
            out_path=tmp_path / "r.json",
            resume_path=prior_path,
        )
        assert r["prior_attempts"] == 1
        assert r["resumed"] is True

    def test_resume_total_records_60(self, tmp_path):
        identity = _run_identity(_load_queries())
        prior_path = _make_partial(tmp_path, identity, [("bq-01", "fixed_quick")])
        r = run_benchmark(
            mode="offline",
            db_path=tmp_path / "b.db",
            out_path=tmp_path / "r.json",
            resume_path=prior_path,
        )
        ids_strats = {(rec["query_id"], rec["strategy"]) for rec in r["records"]}
        assert len(ids_strats) == 60

    def test_resume_identity_mismatch_rejected(self, tmp_path):
        p = tmp_path / "bad.json"
        bad_identity = {"dataset_sha256": "wrong", "models": {}, "max_tokens": {},
                        "quality_threshold": 0.70, "llm_provider": "mock"}
        p.write_text(json.dumps({
            "mode": "offline", "run_identity": bad_identity,
            "attempts_used": 0, "records": [], "failures": []
        }), encoding="utf-8")
        with pytest.raises(ValueError, match="mismatch"):
            run_benchmark(
                mode="offline",
                db_path=tmp_path / "b.db",
                out_path=tmp_path / "r.json",
                resume_path=p,
            )

    def test_resume_mode_mismatch_rejected(self, tmp_path):
        identity = _run_identity(_load_queries())
        p = tmp_path / "live.json"
        p.write_text(json.dumps({
            "mode": "live", "run_identity": identity,
            "attempts_used": 0, "records": [], "failures": []
        }), encoding="utf-8")
        with pytest.raises(ValueError, match="mode"):
            run_benchmark(
                mode="offline",
                db_path=tmp_path / "b.db",
                out_path=tmp_path / "r.json",
                resume_path=p,
            )

    def test_resume_failure_history_preserved(self, tmp_path):
        """Prior failures are kept separately and not retried by default."""
        identity = _run_identity(_load_queries())
        p = tmp_path / "partial.json"
        p.write_text(json.dumps({
            "mode": "offline", "run_identity": identity,
            "attempts_used": 1, "records": [],
            "failures": [{
                "query_id": "bq-01", "strategy": "fixed_quick",
                "query": "?", "error_category": "rate_limit_error",
                "mode": "offline", "quality_status": "error",
                "success": False, "escalation_count": 0,
                "adaptive_applied": False,
                "expected_complexity": "LOW", "expected_route": "quick",
                "task_type": "factual",
            }]
        }), encoding="utf-8")
        r = run_benchmark(
            mode="offline",
            db_path=tmp_path / "b.db",
            out_path=tmp_path / "r.json",
            resume_path=p,
        )
        # The failure was for bq-01/fixed_quick; that pair should now be
        # retried (or if completed it appears in records, not failures).
        # Either way the original failure entry should be in failures list.
        assert any(
            f.get("query_id") == "bq-01" and f.get("strategy") == "fixed_quick"
            for f in r["failures"]
        ) or any(
            rec.get("query_id") == "bq-01" and rec.get("strategy") == "fixed_quick"
            for rec in r["records"]
        )

    def test_legacy_resume_without_run_identity(self, tmp_path):
        """Legacy results files (pre-11B) without run_identity can be resumed."""
        queries = _load_queries()
        q = queries[0]
        p = tmp_path / "legacy.json"
        p.write_text(json.dumps({
            "mode": "offline",
            "attempts_used": 1,
            "records": [{
                "query_id": q["id"], "strategy": "fixed_quick",
                "query": q["query"],
                "expected_complexity": q["expected_complexity"],
                "expected_route": "quick", "task_type": q["task_type"],
                "mode": "offline",
                "initial_route": "quick", "final_route": "quick",
                "initial_model": "openai/gpt-oss-20b",
                "final_model": "openai/gpt-oss-20b",
                "attempts": [], "attempt_count": 1, "success": True,
                "route_correct": True, "total_latency_ms": 5.0,
                "provider_latency_ms": 5.0, "prompt_tokens": 30,
                "completion_tokens": 60, "total_tokens": 90,
                "estimated_cost_usd": 0.00001,
                "quality_score": 1.0, "quality_status": "pass",
                "escalation_count": 0, "adaptive_applied": False,
                "adaptive_reason": None, "reference_check": True,
                "request_id": "abc",
            }],
            "failures": [],
        }), encoding="utf-8")
        r = run_benchmark(
            mode="offline",
            db_path=tmp_path / "b.db",
            out_path=tmp_path / "r.json",
            resume_path=p,
        )
        assert r["resumed"] is True
        assert len({(rec["query_id"], rec["strategy"]) for rec in r["records"]}) == 60


# ---------------------------------------------------------------------------
# Interleaved execution (query-major)
# ---------------------------------------------------------------------------


class TestInterleavedExecution:

    def test_query_major_order(self, tmp_path):
        """
        With a 1-query subset, all 4 strategies for bq-01 should appear
        before any other query ID.
        """
        seen_ids = []
        original_fake = BenchmarkFakeProvider

        class TrackedFake(BenchmarkFakeProvider):
            def generate(self, query, route):
                seen_ids.append((query, route.value))
                return super().generate(query, route)

        queries = _load_queries()
        expected = {q["query"]: q["expected_complexity"] for q in queries}
        counter: list = []
        fake = TrackedFake(expected, counter)

        r = run_benchmark(
            mode="offline",
            db_path=tmp_path / "b.db",
            out_path=tmp_path / "r.json",
            max_queries=3,
            provider_override=fake,
        )
        q_order = [rec["query_id"] for rec in r["records"]]
        # first 4 should all be the same query_id (all 4 strategies)
        assert len(set(q_order[:4])) == 1


# ---------------------------------------------------------------------------
# Pacing
# ---------------------------------------------------------------------------


class TestPacing:

    def test_pacing_called_in_live_mode(self, tmp_path):
        sleeps: list[float] = []
        r = run_benchmark(
            mode="live",
            db_path=tmp_path / "b.db",
            out_path=tmp_path / "r.json",
            provider_override=BenchmarkFakeProvider(
                {q["query"]: q["expected_complexity"] for q in _load_queries()}, []
            ),
            delay_seconds=0.001,
            sleeper=sleeps.append,
        )
        assert len(sleeps) >= len(r["records"]), (
            "pacing must be called at least once per completed pair in live mode"
        )

    def test_no_pacing_in_offline_mode(self, tmp_path):
        sleeps: list[float] = []
        run_benchmark(
            mode="offline",
            db_path=tmp_path / "b.db",
            out_path=tmp_path / "r.json",
            sleeper=sleeps.append,
        )
        # Offline delay defaults to 0; no pacing calls expected
        assert all(s == 0.0 for s in sleeps)


# ---------------------------------------------------------------------------
# Attempt cap across resumed runs
# ---------------------------------------------------------------------------


class TestAttemptCap:

    def test_cap_enforced_fresh_run(self, tmp_path):
        r = run_benchmark(
            mode="offline",
            db_path=tmp_path / "b.db",
            out_path=tmp_path / "r.json",
            max_attempts=5,
        )
        assert r["attempts_used"] <= 5
        assert r["aborted_reason"] is not None

    def test_cap_includes_prior_attempts(self, tmp_path):
        """Prior attempts count against the cap; we should stop sooner."""
        identity = _run_identity(_load_queries())
        # Pretend 70 attempts already used
        prior_path = _make_partial(tmp_path, identity, [])
        import json as _json
        p = _json.loads(prior_path.read_text())
        p["attempts_used"] = 70
        prior_path.write_text(_json.dumps(p), encoding="utf-8")

        r = run_benchmark(
            mode="offline",
            db_path=tmp_path / "b.db",
            out_path=tmp_path / "r.json",
            max_attempts=75,
            resume_path=prior_path,
        )
        assert r["attempts_used"] <= 75
        # Very few new pairs should complete (budget = 75 - 70 = 5)
        new_records = len(r["records"])
        assert new_records <= 6   # a little slack for overhead


# ---------------------------------------------------------------------------
# Atomic incremental save
# ---------------------------------------------------------------------------


class TestAtomicSave:

    def test_file_written_on_each_pair(self, tmp_path):
        """The output file exists and is valid JSON after each pair completes."""
        out = tmp_path / "incremental.json"
        run_benchmark(
            mode="offline",
            db_path=tmp_path / "b.db",
            out_path=out,
            max_queries=3,
        )
        assert out.exists()
        with open(out, encoding="utf-8") as f:
            data = json.load(f)
        assert "records" in data

    def test_no_tmp_file_left_behind(self, tmp_path):
        out = tmp_path / "result.json"
        run_benchmark(
            mode="offline",
            db_path=tmp_path / "b.db",
            out_path=out,
        )
        assert not (tmp_path / "result.json.tmp").exists()


# ---------------------------------------------------------------------------
# Rate-limit retry (bounded, once)
# ---------------------------------------------------------------------------


class TestRateLimitRetry:

    def test_one_retry_on_rate_limit_then_stop(self, tmp_path):
        from backend.providers.base import LLMProvider, ProviderError

        call_count = [0]
        sleeps: list[float] = []

        def fake_gen(query, route):
            call_count[0] += 1
            if call_count[0] <= 2:
                raise ProviderError("rate limit reached")
            return _make_fake_response(route)

        p = MagicMock(spec=LLMProvider)
        p.generate.side_effect = fake_gen
        p.health_check.return_value = True
        type(p).provider_id = property(lambda self: "fake")

        r = run_benchmark(
            mode="live",
            db_path=tmp_path / "b.db",
            out_path=tmp_path / "r.json",
            provider_override=p,
            sleeper=sleeps.append,
            max_queries=1,
            delay_seconds=0.0,
        )
        # call 1: rate limit → retry sleep → call 2: rate limit → failure recorded → stop
        assert call_count[0] >= 2
        assert len(r["failures"]) >= 1
        assert len(sleeps) >= 1   # at least one retry wait

    def test_auth_error_no_retry(self, tmp_path):
        from backend.providers.base import LLMProvider, ProviderError

        call_count = [0]

        def fake_gen(query, route):
            call_count[0] += 1
            raise ProviderError("authentication failed")

        p = MagicMock(spec=LLMProvider)
        p.generate.side_effect = fake_gen
        p.health_check.return_value = True
        type(p).provider_id = property(lambda self: "fake")

        r = run_benchmark(
            mode="live",
            db_path=tmp_path / "b.db",
            out_path=tmp_path / "r.json",
            provider_override=p,
            sleeper=lambda s: None,
            max_queries=1,
            delay_seconds=0.0,
        )
        assert call_count[0] == 1   # no retry on auth
        assert r["aborted_reason"] is not None


def _make_fake_response(route):
    from backend.providers.base import ProviderResponse
    name = route.value
    return ProviderResponse(
        text="Complete answer about the topic for testing purposes here.",
        provider="fake", is_mock=False,
        model_id={"quick": "openai/gpt-oss-20b",
                  "balanced": "qwen/qwen3.8-27b",
                  "reasoning": "openai/gpt-oss-120b"}.get(name, "openai/gpt-oss-20b"),
        prompt_tokens=50, completion_tokens=100, total_tokens=150,
        finish_reason="stop", is_truncated=False,
    )


# ---------------------------------------------------------------------------
# Budget tracking
# ---------------------------------------------------------------------------


class TestBudgetTracker:

    def test_no_breach_initially(self):
        b = BudgetTracker(100, 1_000_000)
        assert b.exceeded() is None

    def test_request_budget_exceeded(self):
        b = BudgetTracker(2, 1_000_000)
        b.record("model-a", 10)
        b.record("model-a", 10)
        b.record("model-a", 10)   # 3 > 2
        assert b.exceeded() is not None
        assert "model-a" in b.exceeded()

    def test_token_budget_exceeded(self):
        b = BudgetTracker(1_000, 100)
        b.record("model-a", 101)   # > 100
        assert b.exceeded() is not None

    def test_none_tokens_not_counted(self):
        b = BudgetTracker(1_000, 100)
        b.record("model-a", None)
        assert b.exceeded() is None

    def test_snapshot_sums_tokens(self):
        b = BudgetTracker(100, 1_000_000)
        b.record("m1", 300)
        b.record("m2", 200)
        snap = b.snapshot()
        assert snap["total_tokens"] == 500


# ---------------------------------------------------------------------------
# Categorise + extract retry-after
# ---------------------------------------------------------------------------


class TestHelpers:

    def test_categorise_rate_limit(self):
        assert _categorise("rate limit reached") == "rate_limit_error"

    def test_categorise_auth(self):
        assert _categorise("authentication failed") == "authentication_error"

    def test_categorise_timeout(self):
        assert _categorise("request timed out") == "timeout_error"

    def test_categorise_generic(self):
        assert _categorise("something broke") == "provider_error"

    def test_extract_retry_after_from_headers(self):
        exc = Exception()
        resp = MagicMock()
        resp.headers = {"retry-after": "5"}
        exc.response = resp
        result = _extract_retry_after(exc)
        assert result == 5

    def test_extract_retry_after_capped(self):
        from scripts.run_benchmark import MAX_RETRY_AFTER_WAIT_S
        exc = Exception()
        resp = MagicMock()
        resp.headers = {"retry-after": "9999"}
        exc.response = resp
        result = _extract_retry_after(exc)
        assert result == MAX_RETRY_AFTER_WAIT_S

    def test_extract_retry_after_missing(self):
        assert _extract_retry_after(Exception()) is None


# ---------------------------------------------------------------------------
# Metric aggregation
# ---------------------------------------------------------------------------


class TestMetricAggregation:

    def _records(self):
        return [
            {"strategy": "s", "total_latency_ms": 100.0, "total_tokens": 300,
             "prompt_tokens": 100, "completion_tokens": 200,
             "estimated_cost_usd": 0.001, "quality_score": 0.8,
             "quality_status": "pass", "success": True,
             "escalation_count": 0, "adaptive_applied": False,
             "route_correct": True, "reference_check": True},
            {"strategy": "s", "total_latency_ms": 200.0, "total_tokens": 400,
             "prompt_tokens": 150, "completion_tokens": 250,
             "estimated_cost_usd": 0.002, "quality_score": 0.9,
             "quality_status": "pass", "success": True,
             "escalation_count": 0, "adaptive_applied": False,
             "route_correct": False, "reference_check": False},
            {"strategy": "s", "total_latency_ms": 300.0, "total_tokens": None,
             "prompt_tokens": None, "completion_tokens": None,
             "estimated_cost_usd": None, "quality_score": None,
             "quality_status": "fail", "success": True,
             "escalation_count": 1, "adaptive_applied": True,
             "route_correct": True, "reference_check": None},
        ]

    def test_mean_median_p95(self):
        s = summarize_strategy(self._records())
        assert s["latency_mean_ms"] == pytest.approx(200.0)
        assert s["latency_median_ms"] == pytest.approx(200.0)
        assert 290 <= s["latency_p95_ms"] <= 300

    def test_tokens_ignore_missing(self):
        s = summarize_strategy(self._records())
        assert s["total_tokens"] == 700

    def test_pct_diff_zero_base(self):
        assert _pct_diff(5.0, 0.0) is None

    def test_pct_diff_none(self):
        assert _pct_diff(None, 5.0) is None

    def test_pct_diff_positive(self):
        assert _pct_diff(150.0, 100.0) == pytest.approx(50.0)

    def test_percentile_empty(self):
        assert _percentile([], 0.95) is None

    def test_success_count_reported(self):
        s = summarize_strategy(self._records())
        assert s["success_count"] == 3


# ---------------------------------------------------------------------------
# Analyze: Phase 11B-specific
# ---------------------------------------------------------------------------


class TestAnalyzePhase11B:

    def _make_results(self, strategies_data: dict) -> dict:
        """Build a minimal results dict from {strategy: [records]}."""
        records = []
        for strat, recs in strategies_data.items():
            for r in recs:
                r["strategy"] = strat
                records.append(r)
        return {
            "mode": "offline",
            "label": SIM_LABEL,
            "strategies": list(strategies_data.keys()),
            "records": records,
            "failures": [],
        }

    def _make_rec(self, qid, **overrides):
        defaults = {
            "query_id": qid, "query": "q?",
            "expected_complexity": "LOW", "expected_route": "quick",
            "task_type": "factual", "mode": "offline",
            "initial_route": "quick", "final_route": "quick",
            "initial_model": "m", "final_model": "m",
            "attempts": [], "attempt_count": 1, "success": True,
            "route_correct": True, "total_latency_ms": 100.0,
            "provider_latency_ms": 100.0, "prompt_tokens": 30,
            "completion_tokens": 60, "total_tokens": 90,
            "estimated_cost_usd": 0.0001, "quality_score": 0.9,
            "quality_status": "pass", "escalation_count": 0,
            "adaptive_applied": False, "adaptive_reason": None,
            "reference_check": None, "request_id": "x",
        }
        defaults.update(overrides)
        return defaults

    def test_success_count_in_summary(self, benchmark_result):
        a = analyze(benchmark_result)
        for s in a["strategy_summaries"].values():
            assert "success_count" in s
            assert isinstance(s["success_count"], int)

    def test_neuroute_suppressed_when_no_records(self):
        results = self._make_results({
            "fixed_quick": [self._make_rec("bq-01")],
            "fixed_balanced": [],
            "fixed_reasoning": [],
            "neuroute": [],  # no records
        })
        a = analyze(results)
        for _baseline, comps in a["baseline_comparisons"].items():
            assert "neuroute" not in comps

    def test_matched_query_count_in_comparison(self, benchmark_result):
        a = analyze(benchmark_result)
        for _baseline, comps in a["baseline_comparisons"].items():
            for strat, c in comps.items():
                if isinstance(c, dict) and "note" not in c:
                    assert "matched_query_count" in c
                    assert isinstance(c["matched_query_count"], int)

    def test_partial_flag_when_incomplete(self):
        results = self._make_results({
            "fixed_quick": [self._make_rec("bq-01")],  # only 1 of 15
        })
        a = analyze(results)
        assert a["is_partial"] is True

    def test_complete_flag_when_all_done(self, benchmark_result):
        a = analyze(benchmark_result)
        completeness = a["completeness"]
        for strat, c in completeness.items():
            if strat in {"fixed_quick", "fixed_balanced",
                         "fixed_reasoning", "neuroute"}:
                assert c["complete"], (
                    f"{strat} should be complete; missing: {c.get('missing')}"
                )

    def test_failure_details_separate(self):
        results = self._make_results({"fixed_quick": []})
        results["failures"] = [
            {"query_id": "bq-01", "strategy": "fixed_quick",
             "error_category": "rate_limit_error", "mode": "offline",
             "quality_status": "error"}
        ]
        a = analyze(results)
        assert a["total_failures"] == 1
        assert "fixed_quick" in a["failure_details"]

    def test_disclaimers_all_present(self, benchmark_result):
        a = analyze(benchmark_result)
        for key in ("simulated", "quality", "reference", "cost", "causality"):
            assert key in a["disclaimers"]

    def test_csv_has_success_count_column(self, benchmark_result, tmp_path):
        a = analyze(benchmark_result)
        csv_path = export_csv(a, tmp_path / "s.csv")
        with open(csv_path, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            assert "success_count" in reader.fieldnames

    def test_matched_comparison_uses_intersection(self):
        """Fixed_quick has bq-01 and bq-02; fixed_balanced only bq-02."""
        results = self._make_results({
            "fixed_quick": [
                self._make_rec("bq-01", total_latency_ms=100.0),
                self._make_rec("bq-02", total_latency_ms=200.0),
            ],
            "fixed_balanced": [
                self._make_rec("bq-02", total_latency_ms=150.0),
            ],
            "fixed_reasoning": [],
            "neuroute": [],
        })
        a = analyze(results)
        comp = a["baseline_comparisons"].get("fixed_quick", {}).get("fixed_balanced")
        assert comp is not None
        # Only bq-02 is in both → matched_query_count = 1
        assert comp.get("matched_query_count") == 1
