"""
Comparative Inference Benchmark – NeuroRoute Phase 11 / 11B.

Compares four routing strategies on identical queries:
  fixed_quick, fixed_balanced, fixed_reasoning — single-route baselines
    (bypass adaptive routing and escalation; same provider interface and
     quality verification as the full pipeline).
  neuroute — full pipeline (hybrid classification, adaptive routing on an
    ISOLATED benchmark database, quality verification, bounded escalation,
    cost estimation, persistence to the isolated DB).

Modes
-----
offline (default)  Deterministic fake provider; all results are SIMULATED
                    and clearly labelled. No API quota consumed.
live   (--live)     Real Groq inference; REQUIRES the explicit --live flag
                    and an interactive 'yes' confirmation. Sequential,
                    retries disabled, request pacing (default 10 s),
                    conservative per-model request/token budgets, and a
                    cumulative 75-attempt cap.

Resume (Phase 11B)
------------------
--resume continues a previous (partial) run from results_live.json:
  * successfully completed (query, strategy) pairs are NEVER repeated;
  * previously rate-limited pairs are retried within the remaining budget;
  * failure history is preserved in a separate ``failures`` list;
  * run identity (dataset fingerprint, models, generation settings) is
    validated before merging — incompatible runs are rejected;
  * the isolated benchmark database is PRESERVED across resume so the
    adaptive-history condition evolves rather than resetting (reported
    honestly; it is no longer cold-start after the first live run);
  * results are saved atomically after every completed pair.

Usage:
    python scripts/run_benchmark.py                          # offline
    python scripts/run_benchmark.py --live                   # live, explicit
    python scripts/run_benchmark.py --live --resume          # resume live
    python scripts/run_benchmark.py --live --resume --max-queries 6 --delay-seconds 15
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Callable, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config import load_settings
from backend.db.cost_estimator import CostEstimator
from backend.db.repository import InferenceRepository
from backend.inference import InferenceService
from backend.ml.hybrid import HybridComplexityClassifier
from backend.providers.base import LLMProvider, ProviderError, ProviderResponse
from backend.router.adaptive_router import AdaptiveRouter
from backend.router.analyzer import QueryAnalyzer
from backend.router.quality_verifier import QualityVerifier
from backend.schemas import Complexity, ModelTier, Route

ROOT = Path(__file__).resolve().parent.parent
QUERIES_FILE = ROOT / "data" / "benchmark_queries.json"
BENCH_DIR = ROOT / "benchmarks"
DEFAULT_RESULTS = {"offline": BENCH_DIR / "results_offline.json",
                   "live": BENCH_DIR / "results_live.json"}

ORDER = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}
ROUTE_FOR_COMPLEXITY = {"LOW": "quick", "MEDIUM": "balanced", "HIGH": "reasoning"}
STRATEGY_ORDER = ["fixed_quick", "fixed_balanced", "fixed_reasoning", "neuroute"]
FIXED_ROUTES = {"fixed_quick": Route.QUICK,
                "fixed_balanced": Route.BALANCED,
                "fixed_reasoning": Route.REASONING}
SIM_LABEL = ("SIMULATED — offline mode, deterministic fake provider. "
             "Latency/tokens/cost are simulated, NOT live measurements.")
LIVE_LABEL = ("LIVE — real Groq inference; cost figures are ESTIMATES, "
              "not actual billing.")

# Conservative budget defaults (live mode).
BUDGET_REQUESTS_PER_MODEL = 30
BUDGET_TOTAL_TOKENS = 400_000
MAX_RETRY_AFTER_WAIT_S = 60     # never wait longer than this
MAX_RETRIES_PER_PAIR = 1       # at most one bounded retry per pair


# ---------------------------------------------------------------------------
# Run identity
# ---------------------------------------------------------------------------


def _load_queries() -> list[dict]:
    with open(QUERIES_FILE, encoding="utf-8") as f:
        return json.load(f)["queries"]


def _dataset_fingerprint(queries: list[dict]) -> str:
    h = hashlib.sha256()
    for q in queries:
        h.update(q["id"].encode())
        h.update(q["query"].encode())
    return h.hexdigest()


def _run_identity(queries: list[dict]) -> dict:
    """Everything that must match between the original and resumed run."""
    from backend.providers.groq_provider import _MAX_TOKENS, _build_model_map
    s = load_settings()
    models = _build_model_map(s)
    return {
        "dataset_sha256": _dataset_fingerprint(queries),
        "query_count": len(queries),
        "models": {r.value: m for r, m in models.items()},
        "max_tokens": {r.value: t for r, t in _MAX_TOKENS.items()},
        "quality_threshold": s.quality_threshold,
        "llm_provider": s.llm_provider,
    }


def _legacy_identity_matches(prior: dict, current: dict) -> tuple[bool, str]:
    """
    Validate a legacy (pre-11B) results file against the current
    configuration by reconstructing what can be checked: every recorded
    query_id must exist in the current dataset, and every recorded model
    must still be in the configured model map.
    """
    current_ids = {q["id"] for q in _load_queries()}
    models = set()
    for r in prior.get("records", []):
        if r.get("query_id") not in current_ids:
            return False, f"unknown query_id {r.get('query_id')!r}."
        for m in (r.get("initial_model"), r.get("final_model")):
            if m:
                models.add(m)
    current_models = set(current["models"].values())
    unknown = models - current_models
    if unknown:
        return False, f"models no longer configured: {sorted(unknown)}."
    if prior.get("query_count") not in (None, current["query_count"]) \
            and prior.get("query_count") != len(_load_queries()):
        # only reject on a definite mismatch
        if prior.get("query_count") and prior["query_count"] > current["query_count"]:
            return False, "dataset size changed."
    return True, ""


def _identity_matches(existing: dict, current: dict) -> tuple[bool, str]:
    for key in ("dataset_sha256", "models", "max_tokens",
                "quality_threshold", "llm_provider"):
        if existing.get(key) != current.get(key):
            return False, (
                f"Run identity mismatch on '{key}': previous="
                f"{existing.get(key)!r} current={current.get(key)!r}. "
                "Refusing to merge incompatible runs."
            )
    return True, ""


# ---------------------------------------------------------------------------
# Deterministic balanced subset (--max-queries)
# ---------------------------------------------------------------------------


def _select_subset(queries: list[dict], max_queries: Optional[int]) -> list[dict]:
    """
    Deterministic, complexity-balanced subset.

    Selection rule: group queries by expected complexity in file order,
    then take round-robin (LOW, MEDIUM, HIGH, LOW, ...) until the target
    size is reached.  This keeps the 5/5/5 balance as closely as the
    target allows and is fully reproducible.
    """
    if max_queries is None or max_queries >= len(queries):
        return queries
    if max_queries <= 0:
        raise ValueError("max_queries must be >= 1")
    groups: dict[str, list[dict]] = {"LOW": [], "MEDIUM": [], "HIGH": []}
    for q in queries:
        groups[q["expected_complexity"]].append(q)
    selected: list[dict] = []
    idx = 0
    tiers = ["LOW", "MEDIUM", "HIGH"]
    while len(selected) < max_queries:
        tier = tiers[idx % 3]
        pool = groups[tier]
        # find first not-yet-selected in this tier
        take = next((q for q in pool if q not in selected), None)
        if take is not None:
            selected.append(take)
        idx += 1
        if idx > 3 * len(queries):
            break
    return selected[:max_queries]


# ---------------------------------------------------------------------------
# Budget tracker
# ---------------------------------------------------------------------------


class BudgetTracker:
    """Conservative per-model request and token budget tracking."""

    def __init__(self, max_requests_per_model: int, max_total_tokens: int):
        self._max_req = max_requests_per_model
        self._max_tok = max_total_tokens
        self.requests_per_model: dict[str, int] = {}
        self.tokens_per_model: dict[str, int] = {}

    def record(self, model_id: Optional[str], total_tokens: Optional[int]) -> None:
        mid = model_id or "unknown"
        self.requests_per_model[mid] = self.requests_per_model.get(mid, 0) + 1
        if total_tokens:
            self.tokens_per_model[mid] = (self.tokens_per_model.get(mid, 0)
                                          + total_tokens)

    def exceeded(self) -> Optional[str]:
        for mid, n in self.requests_per_model.items():
            if n > self._max_req:
                return (f"Request budget exceeded for model {mid} "
                        f"({n} > {self._max_req}); partial results saved.")
        total = sum(self.tokens_per_model.values())
        if total > self._max_tok:
            return (f"Token budget exceeded ({total:,} > {self._max_tok:,}); "
                    "partial results saved.")
        return None

    def snapshot(self) -> dict:
        return {
            "requests_per_model": dict(self.requests_per_model),
            "tokens_per_model": dict(self.tokens_per_model),
            "total_tokens": sum(self.tokens_per_model.values()),
        }


# ---------------------------------------------------------------------------
# Retry-After extraction
# ---------------------------------------------------------------------------


def _extract_retry_after(exc: Exception) -> Optional[int]:
    """
    Pull a bounded Retry-After (seconds) from the provider exception
    (response headers when the SDK exposes them).  Capped at
    MAX_RETRY_AFTER_WAIT_S — never wait indefinitely.
    """
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None)
    if headers:
        raw = headers.get("retry-after") or headers.get("Retry-After")
        if raw:
            try:
                return min(int(raw), MAX_RETRY_AFTER_WAIT_S)
            except (TypeError, ValueError):
                pass
    return None


# ---------------------------------------------------------------------------
# Offline deterministic provider
# ---------------------------------------------------------------------------


class BenchmarkFakeProvider(LLMProvider):
    """
    Deterministic offline provider.  Response adequacy depends on the
    route tier vs the query's expected complexity.  Latency, tokens and
    model IDs are fixed per route and are SIMULATED values.
    """

    _TIER = {"quick": 0, "balanced": 1, "reasoning": 2}
    _MODEL = {"quick": "openai/gpt-oss-20b",
              "balanced": "qwen/qwen3.8-27b",
              "reasoning": "openai/gpt-oss-120b"}
    _TOKENS = {"quick": (30, 60), "balanced": (60, 150), "reasoning": (100, 350)}
    _SLEEP = {"quick": 0.005, "balanced": 0.015, "reasoning": 0.030}

    def __init__(self, expected: dict[str, str], call_counter: list) -> None:
        self._expected = expected
        self._counter = call_counter

    @property
    def provider_id(self) -> str:
        return "benchmark-fake"

    def generate(self, query: str, route: Route) -> ProviderResponse:
        self._counter.append(1)
        route_name = route.value
        time.sleep(self._SLEEP[route_name])
        expected = self._expected.get(query, "MEDIUM")
        ok = self._TIER[route_name] >= ORDER[expected]
        pt, ct = self._TOKENS[route_name]
        if ok:
            text = (
                f"This is a complete and thorough answer to the question about "
                f"{query.rstrip('?').lower()}. The reasoning covers the key aspects "
                f"because the analysis addresses the main components, therefore the "
                f"explanation is detailed and structured for full coverage. "
                f"Additional supporting detail and examples are provided here."
            )
        else:
            text = "truncated partial output pending"
        return ProviderResponse(
            text=text, provider="benchmark-fake", is_mock=False,
            model_id=self._MODEL[route_name],
            prompt_tokens=pt, completion_tokens=ct, total_tokens=pt + ct,
            finish_reason="stop", is_truncated=False,
        )

    def health_check(self) -> bool:
        return True


# ---------------------------------------------------------------------------
# Live provider (no retries, counting)
# ---------------------------------------------------------------------------


class CountingLiveProvider:
    """Wraps GroqLLMProvider; counts calls; retries disabled."""

    def __init__(self, counter: list) -> None:
        import dataclasses
        from backend.providers.groq_provider import GroqLLMProvider
        s = dataclasses.replace(load_settings(), groq_max_retries=0)
        self._inner = GroqLLMProvider(s)
        self._counter = counter

    @property
    def provider_id(self) -> str:
        return "groq"

    def generate(self, query: str, route: Route) -> ProviderResponse:
        self._counter.append(1)
        return self._inner.generate(query, route)

    def health_check(self) -> bool:
        return self._inner.health_check()


# ---------------------------------------------------------------------------
# Forced-route engine (fixed strategies)
# ---------------------------------------------------------------------------


class ForcedRouteEngine:
    def __init__(self, route: Route) -> None:
        self._route = route
        self._tier = {Route.QUICK: ModelTier.LIGHTWEIGHT,
                      Route.BALANCED: ModelTier.INTERMEDIATE,
                      Route.REASONING: ModelTier.ADVANCED}[route]

    def decide(self, analysis):
        from backend.schemas import RouteDecision
        return RouteDecision(
            task_type=analysis.task_type, complexity=analysis.complexity,
            selected_route=self._route, model_tier=self._tier,
            routing_reason=f"benchmark fixed route: {self._route.value}",
            routing_method="policy",
        )

    def health_check(self) -> bool:
        return True


# ---------------------------------------------------------------------------
# Record extraction
# ---------------------------------------------------------------------------


def _record_from_response(q: dict, strategy: str, resp, mode: str) -> dict:
    attempts = resp.attempt_history or []
    ref_contains = q.get("reference_contains") or []
    ref_check = None
    if ref_contains:
        text = (resp.response or "").lower()
        ref_check = any(r.lower() in text for r in ref_contains)
    return {
        "query_id": q["id"], "query": q["query"],
        "expected_complexity": q["expected_complexity"],
        "expected_route": ROUTE_FOR_COMPLEXITY[q["expected_complexity"]],
        "task_type": q["task_type"], "strategy": strategy, "mode": mode,
        "initial_route": resp.initial_route,
        "final_route": resp.final_route or resp.selected_route.value,
        "initial_model": (attempts[0].get("model_id") if attempts else None),
        "final_model": resp.model_id, "attempts": attempts,
        "attempt_count": len(attempts),
        "success": bool(resp.response and resp.response.strip()),
        "route_correct": (resp.initial_route ==
                          ROUTE_FOR_COMPLEXITY[q["expected_complexity"]]),
        "total_latency_ms": resp.total_latency_ms,
        "provider_latency_ms": resp.provider_latency_ms,
        "prompt_tokens": resp.prompt_tokens,
        "completion_tokens": resp.completion_tokens,
        "total_tokens": resp.total_tokens,
        "estimated_cost_usd": resp.estimated_cost_usd,
        "quality_score": resp.quality_score,
        "quality_status": resp.quality_status,
        "escalation_count": resp.escalation_count or 0,
        "adaptive_applied": (resp.adaptive_applied
                             if resp.adaptive_applied is not None else False),
        "adaptive_reason": resp.adaptive_reason,
        "reference_check": ref_check,
        "request_id": resp.request_id,
    }


def _failure_record(q: dict, strategy: str, mode: str, category: str) -> dict:
    return {
        "query_id": q["id"], "query": q["query"],
        "expected_complexity": q["expected_complexity"],
        "expected_route": ROUTE_FOR_COMPLEXITY[q["expected_complexity"]],
        "task_type": q["task_type"], "strategy": strategy, "mode": mode,
        "initial_route": None, "final_route": None,
        "initial_model": None, "final_model": None,
        "attempts": [], "attempt_count": 0,
        "success": False, "route_correct": False,
        "total_latency_ms": None, "provider_latency_ms": None,
        "prompt_tokens": None, "completion_tokens": None,
        "total_tokens": None, "estimated_cost_usd": None,
        "quality_score": None, "quality_status": "error",
        "escalation_count": 0, "adaptive_applied": False,
        "adaptive_reason": None, "reference_check": None,
        "request_id": None, "error_category": category,
    }


def _categorise(msg: str) -> str:
    for pat, cat in [
        ("rate limit", "rate_limit_error"),
        ("authentication", "authentication_error"),
        ("unauthorized", "authentication_error"),
        ("quota", "quota_error"),
        ("timeout", "timeout_error"),
        ("timed out", "timeout_error"),
        ("not found", "model_not_found"),
    ]:
        if pat in msg:
            return cat
    return "provider_error"


_FATAL_CATEGORIES = {"authentication_error", "quota_error"}


# ---------------------------------------------------------------------------
# Atomic incremental save
# ---------------------------------------------------------------------------


def _atomic_save(result: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    os.replace(tmp, path)


def save_results(result: dict, out_path: Path) -> Path:
    _atomic_save(result, out_path)
    return out_path


# ---------------------------------------------------------------------------
# Benchmark execution
# ---------------------------------------------------------------------------


def run_benchmark(
    mode: str = "offline",
    max_attempts: int = 75,
    db_path: Optional[Path] = None,
    resume_path: Optional[Path] = None,
    delay_seconds: Optional[float] = None,
    max_queries: Optional[int] = None,
    provider_override: Optional[LLMProvider] = None,
    out_path: Optional[Path] = None,
    budget_requests_per_model: int = BUDGET_REQUESTS_PER_MODEL,
    budget_total_tokens: int = BUDGET_TOTAL_TOKENS,
    sleeper: Optional[Callable[[float], None]] = None,
) -> dict:
    """
    Execute (or resume) the benchmark.

    Parameters
    ----------
    mode : "offline" | "live"
    max_attempts : cumulative provider-call budget ACROSS resumed runs.
    db_path : isolated benchmark database (preserved on resume).
    resume_path : previous results JSON to resume from (live).
    delay_seconds : pacing between provider calls (live default 10 s).
    max_queries : deterministic complexity-balanced subset size.
    provider_override : test hook — inject a custom provider.
    sleeper : test hook — replace time.sleep (pacing/retry waits).
    """
    if mode not in ("offline", "live"):
        raise ValueError("mode must be 'offline' or 'live'")
    if delay_seconds is None:
        delay_seconds = 10.0 if mode == "live" else 0.0
    sleeper = sleeper or time.sleep

    all_queries = _load_queries()
    queries = _select_subset(all_queries, max_queries)
    identity = _run_identity(all_queries)

    # ---------------- Resume handling ----------------
    prior_records: list[dict] = []
    prior_failures: list[dict] = []
    prior_attempts = 0
    resuming = False
    if resume_path is not None and Path(resume_path).exists():
        with open(resume_path, encoding="utf-8") as f:
            prior = json.load(f)
        if prior.get("mode") != mode:
            raise ValueError(
                f"Resume file mode '{prior.get('mode')}' does not match "
                f"requested mode '{mode}'."
            )
        if "run_identity" in prior:
            ok, why = _identity_matches(prior["run_identity"], identity)
            if not ok:
                raise ValueError(why)
        else:
            # Legacy file (pre-11B): reconstruct identity from its records.
            legacy_ok, legacy_why = _legacy_identity_matches(prior, identity)
            if not legacy_ok:
                raise ValueError(
                    f"Legacy run incompatible with current configuration: "
                    f"{legacy_why} Refusing to merge."
                )
        for r in prior.get("records", []):
            if r.get("quality_status") == "error":
                prior_failures.append(r)
            else:
                prior_records.append(r)
        # Older files have no separate failures list; keep theirs too.
        for r in prior.get("failures", []):
            prior_failures.append(r)
        prior_attempts = prior.get("attempts_used", 0)
        resuming = True
        print(f"Resuming: {len(prior_records)} completed pairs preserved, "
              f"{len(prior_failures)} prior failure(s) kept separately, "
              f"{prior_attempts} attempts already used of {max_attempts}.")

    completed_pairs = {(r["query_id"], r["strategy"]) for r in prior_records}

    # ---------------- Isolated benchmark database ----------------
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    db_path = Path(db_path) if db_path else (BENCH_DIR / "benchmark.db")
    if resuming:
        # Preserve the existing benchmark DB (adaptive-history continuity).
        if not db_path.exists():
            print(f"  Note: benchmark DB {db_path} not found on resume; "
                  "adaptive state cannot be reconstructed — starting cold. "
                  "Cold-start comparisons are reported separately.")
    else:
        if db_path.exists():
            db_path.unlink()   # fresh cold start for a NEW run
    repo = InferenceRepository(db_path=str(db_path))
    repo.init_schema()

    adaptive_condition = (
        "Resumed run: isolated benchmark database carried over from the "
        "previous run; adaptive history has accumulated and is NO LONGER "
        "cold-start. Comparisons with the original cold-start offline "
        "results are not like-for-like."
        if resuming else
        "Cold start: isolated empty benchmark database; adaptive routing "
        "retains the baseline route for every query in this run."
    )

    # ---------------- Services ----------------
    verifier = QualityVerifier(threshold=load_settings().quality_threshold)
    cost_estimator = CostEstimator()
    hybrid = HybridComplexityClassifier(mode="hybrid", ml_threshold=0.50).load_ml()
    analyzer = QueryAnalyzer(classifier=hybrid)
    adaptive = AdaptiveRouter(repository=repo)

    call_counter: list = [None] * prior_attempts   # prior calls count
    if provider_override is not None:
        provider = provider_override
    elif mode == "offline":
        expected = {q["query"]: q["expected_complexity"] for q in all_queries}
        provider = BenchmarkFakeProvider(expected, call_counter)
    else:
        provider = CountingLiveProvider(call_counter)

    budget = BudgetTracker(budget_requests_per_model, budget_total_tokens)
    records: list[dict] = list(prior_records)
    failures: list[dict] = list(prior_failures)
    aborted_reason: Optional[str] = None

    services: dict[str, InferenceService] = {}
    for strategy in STRATEGY_ORDER:
        fixed = strategy in FIXED_ROUTES
        svc = InferenceService(
            provider=provider, analyzer=analyzer, verifier=verifier,
            repository=repo, cost_estimator=cost_estimator,
            adaptive_router=None if fixed else adaptive,
            escalation_enabled=not fixed,
            max_escalations=0 if fixed else 1,
        )
        if fixed:
            svc._engine = ForcedRouteEngine(FIXED_ROUTES[strategy])
        services[strategy] = svc

    def _save() -> None:
        _atomic_save(_assemble_result(), _out_path)

    _out_path = out_path if out_path is not None else DEFAULT_RESULTS[mode]

    def _assemble_result() -> dict:
        return {
            "mode": mode,
            "label": SIM_LABEL if mode == "offline" else LIVE_LABEL,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "strategies": STRATEGY_ORDER,
            "query_count": len(queries),
            "max_attempts": max_attempts,
            "attempts_used": len(call_counter),
            "aborted_reason": aborted_reason,
            "adaptive_start_condition": adaptive_condition,
            "run_identity": identity,
            "resumed": resuming,
            "prior_attempts": prior_attempts,
            "query_subset": [q["id"] for q in queries] if max_queries else None,
            "records": records,
            "failures": failures,
            "budget": budget.snapshot(),
        }

    def _save() -> None:
        _atomic_save(_assemble_result(), out_path)

    # ---------------- Interleaved execution: query-major ----------------
    stop = False
    for q in queries:
        if stop:
            break
        for strategy in STRATEGY_ORDER:
            if stop:
                break
            if (q["id"], strategy) in completed_pairs:
                continue   # already measured — never repeat
            if len(call_counter) >= max_attempts:
                aborted_reason = (
                    f"Cumulative attempt cap reached ({max_attempts}); "
                    "partial results saved."
                )
                _save()
                stop = True
                break

            svc = services[strategy]
            retry_used = False
            while True:
                try:
                    if mode == "live" and delay_seconds > 0:
                        sleeper(delay_seconds)     # pacing
                    resp = svc.run(q["query"])
                    rec = _record_from_response(q, strategy, resp, mode)
                    records.append(rec)
                    completed_pairs.add((q["id"], strategy))
                    for a in (resp.attempt_history or []):
                        budget.record(a.get("model_id"), a.get("total_tokens"))
                    over = budget.exceeded()
                    if over:
                        aborted_reason = over
                        _save()
                        stop = True
                    else:
                        _save()   # incremental atomic save per pair
                    break
                except ProviderError as exc:
                    cat = _categorise(str(exc).lower())
                    # Count the failed call against the budget.
                    if cat == "rate_limit_error" and not retry_used \
                            and len(call_counter) < max_attempts:
                        retry_used = True
                        wait = _extract_retry_after(exc)
                        if wait is None:
                            wait = min(delay_seconds or 10.0,
                                       MAX_RETRY_AFTER_WAIT_S)
                        print(f"  Rate limit on {q['id']}/{strategy}; "
                              f"waiting {wait:.0f}s for one bounded retry.")
                        sleeper(wait)
                        continue     # the single bounded retry
                    failures.append(_failure_record(q, strategy, mode, cat))
                    _save()           # save immediately on failure
                    if cat in _FATAL_CATEGORIES or mode == "live":
                        aborted_reason = (
                            f"Live benchmark stopped on {cat}; "
                            "partial results saved."
                        )
                        _save()
                        stop = True
                    break
                except ValueError:
                    raise

    _save()
    return _assemble_result()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="NeuroRoute comparative inference benchmark",
    )
    parser.add_argument("--live", action="store_true",
                        help="EXPLICIT authorization for live Groq inference. "
                             "Offline (simulated) is the default.")
    parser.add_argument("--resume", action="store_true",
                        help="Resume a previous partial run of the same mode "
                             "from benchmarks/results_<mode>.json. Completed "
                             "query-strategy pairs are never repeated.")
    parser.add_argument("--delay-seconds", type=float, default=None,
                        help="Pacing delay between live provider calls "
                             "(default 10 seconds in live mode, 0 offline).")
    parser.add_argument("--max-queries", type=int, default=None,
                        help="Run a deterministic, complexity-balanced subset "
                             "(round-robin LOW/MEDIUM/HIGH in file order).")
    parser.add_argument("--out", type=Path, default=None,
                        help="Output JSON path (default: benchmarks/results_<mode>.json).")
    args = parser.parse_args()

    mode = "live" if args.live else "offline"
    out = args.out or DEFAULT_RESULTS[mode]

    print("=" * 66)
    print(f"  NeuroRoute benchmark — mode: {mode.upper()}"
          + ("  [RESUME]" if args.resume else ""))
    print("=" * 66)

    resume_path = (DEFAULT_RESULTS[mode] if args.resume and
                   DEFAULT_RESULTS[mode].exists() else None)
    if args.resume and resume_path is None:
        print(f"No previous {mode} results found — starting fresh.")
    # Never touch the backup file (results_live_partial.json).

    if mode == "live":
        confirm = input(
            "Live mode will make REAL Groq API calls (bounded by pacing, "
            "budgets and the 75-attempt cap; costs apply). "
            "Type 'yes' to proceed: "
        )
        if confirm.strip().lower() != "yes":
            print("Aborted by user.")
            sys.exit(0)

    result = run_benchmark(
        mode=mode,
        resume_path=resume_path,
        delay_seconds=args.delay_seconds,
        max_queries=args.max_queries,
        out_path=out,
    )

    print(f"\nRecords: {len(result['records'])}  "
          f"failures kept: {len(result['failures'])}  "
          f"attempts: {result['attempts_used']}/{result['max_attempts']}")
    if result["aborted_reason"]:
        print(f"  ! {result['aborted_reason']}")
    print(f"Results saved -> {out}")
    print("Run scripts/analyze_benchmark.py to aggregate and export.")


if __name__ == "__main__":
    main()
