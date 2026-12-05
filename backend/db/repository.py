"""
SQLite Repository – NeuroRoute Phase 9.

Stores per-request inference metadata, per-attempt detail rows, and user
feedback.  Raw query text and AI response text are intentionally NOT stored
(privacy / data-minimisation).  API keys and stack traces are never stored.

Schema
------
  requests  — one row per POST /chat call
  attempts  — one row per inference attempt within a request
  feedback  — one-per-request user thumbs up / down

Design rules
------------
* Connection-per-operation with WAL mode and a 5-second busy timeout,
  which is safe for concurrent FastAPI async workers running in threads.
* All writes use parameterised queries; no string interpolation on inputs.
* Schema is initialised idempotently via CREATE TABLE IF NOT EXISTS.
* A persistence failure must NEVER discard a successful inference result.
  Callers must catch RepositoryError and handle it gracefully.
* Only sanitised, non-sensitive error categories are stored (never raw
  exception messages that might contain credentials or PII).
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class RepositoryError(Exception):
    """Raised when a database operation fails.  Message never contains secrets."""


# ---------------------------------------------------------------------------
# DDL
# ---------------------------------------------------------------------------

_DDL = """
-- Core request record (no raw query or response text)
CREATE TABLE IF NOT EXISTS requests (
    request_id          TEXT PRIMARY KEY,
    created_at          TEXT NOT NULL,          -- ISO-8601 UTC
    task_type           TEXT,
    complexity          TEXT,
    classification_source TEXT,
    initial_route       TEXT,
    final_route         TEXT,
    provider            TEXT,
    model_id            TEXT,
    is_mock             INTEGER NOT NULL,        -- 0 or 1
    prompt_tokens       INTEGER,
    completion_tokens   INTEGER,
    total_tokens        INTEGER,
    provider_latency_ms REAL,
    total_latency_ms    REAL,
    quality_score       REAL,
    quality_status      TEXT,
    escalation_count    INTEGER NOT NULL DEFAULT 0,
    escalation_reason   TEXT,
    estimated_cost_usd  REAL,                   -- NULL when unavailable
    cost_model_id       TEXT,                   -- model used for pricing
    persistence_ok      INTEGER NOT NULL DEFAULT 1,
    baseline_route      TEXT,                   -- Phase 10: baseline policy route
    adaptive_route      TEXT,                   -- Phase 10: adaptive-selected route
    adaptive_applied    INTEGER,                -- Phase 10: 1 when adaptive changed route
    adaptive_reason     TEXT,                   -- Phase 10: decision explanation
    adaptive_sample_count INTEGER                -- Phase 10: observations backing decision
);

-- Per-attempt detail (one request → one or more attempts)
CREATE TABLE IF NOT EXISTS attempts (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id          TEXT NOT NULL REFERENCES requests(request_id),
    attempt_number      INTEGER NOT NULL,
    route               TEXT,
    model_id            TEXT,
    quality_score       REAL,
    quality_status      TEXT,
    prompt_tokens       INTEGER,
    completion_tokens   INTEGER,
    total_tokens        INTEGER,
    latency_ms          REAL,
    is_truncated        INTEGER,                -- 0/1/NULL
    error_category      TEXT,                  -- sanitised error type or NULL
    estimated_cost_usd  REAL
);

-- User feedback (at most one per request)
CREATE TABLE IF NOT EXISTS feedback (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id  TEXT NOT NULL UNIQUE REFERENCES requests(request_id),
    created_at  TEXT NOT NULL,
    rating      TEXT NOT NULL CHECK(rating IN ('helpful','not_helpful'))
);

-- Indexes for common query patterns
CREATE INDEX IF NOT EXISTS idx_requests_created_at    ON requests(created_at);
CREATE INDEX IF NOT EXISTS idx_requests_provider      ON requests(provider);
CREATE INDEX IF NOT EXISTS idx_requests_final_route   ON requests(final_route);
CREATE INDEX IF NOT EXISTS idx_requests_is_mock       ON requests(is_mock);
CREATE INDEX IF NOT EXISTS idx_attempts_request_id    ON attempts(request_id);
CREATE INDEX IF NOT EXISTS idx_feedback_request_id    ON feedback(request_id);
CREATE INDEX IF NOT EXISTS idx_requests_task_type     ON requests(task_type);
CREATE INDEX IF NOT EXISTS idx_requests_complexity    ON requests(complexity);
CREATE INDEX IF NOT EXISTS idx_requests_initial_route  ON requests(initial_route);
"""

# ---------------------------------------------------------------------------
# Phase 10 migration — add columns to existing tables without destroying data
# ---------------------------------------------------------------------------

_MIGRATIONS: list[str] = [
    # ALTER statements — executed only if the column does not exist yet.
    "ALTER TABLE requests ADD COLUMN baseline_route TEXT",
    "ALTER TABLE requests ADD COLUMN adaptive_route TEXT",
    "ALTER TABLE requests ADD COLUMN adaptive_applied INTEGER",
    "ALTER TABLE requests ADD COLUMN adaptive_reason TEXT",
    "ALTER TABLE requests ADD COLUMN adaptive_sample_count INTEGER",
    # Phase 10 index (safe after the columns exist).
    "CREATE INDEX IF NOT EXISTS idx_requests_baseline_route ON requests(baseline_route)",
]

# ---------------------------------------------------------------------------
# Connection factory
# ---------------------------------------------------------------------------

# Thread-local so each thread gets its own connection (safe for WSGI/threads)
_local = threading.local()


def _get_conn(db_path: str) -> sqlite3.Connection:
    """Return (or create) the thread-local connection for *db_path*."""
    key = f"conn_{db_path}"
    conn = getattr(_local, key, None)
    if conn is None:
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(db_path, check_same_thread=False, timeout=5)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        setattr(_local, key, conn)
    return conn


# ---------------------------------------------------------------------------
# Repository
# ---------------------------------------------------------------------------


class InferenceRepository:
    """
    Thread-safe SQLite repository for NeuroRoute inference metadata.

    Usage::

        repo = InferenceRepository(db_path="neuroroute.db")
        repo.init_schema()
        request_id = repo.save_request(chat_response, estimated_cost_usd=0.0012)

    Parameters
    ----------
    db_path:
        Absolute or relative path to the SQLite file.  Created automatically.
    """

    def __init__(self, db_path: str = "neuroroute.db") -> None:
        self._db_path = db_path

    @property
    def db_path(self) -> str:
        return self._db_path

    def init_schema(self) -> None:
        """Create tables, indexes, and run non-destructive migrations (idempotent)."""
        try:
            conn = _get_conn(self._db_path)
            conn.executescript(_DDL)
            self._run_migrations(conn)
            conn.commit()
        except sqlite3.Error as exc:
            raise RepositoryError(f"Schema initialisation failed: {type(exc).__name__}") from exc

    @staticmethod
    def _run_migrations(conn: sqlite3.Connection) -> None:
        """
        Apply column additions to existing tables without destroying data.

        ALTER statements are guarded by a column-existence check so the
        migration is safe on both fresh and legacy databases.  The index
        statement runs unconditionally (IF NOT EXISTS).
        Pre-existing rows keep their original values; new columns are NULL.
        """
        existing = {
            row[1] for row in conn.execute("PRAGMA table_info(requests)")
        }
        for stmt in _MIGRATIONS:
            if stmt.startswith("ALTER TABLE"):
                col_name = stmt.split("ADD COLUMN")[1].split()[0]
                if col_name in existing:
                    continue   # already migrated
            conn.execute(stmt)

    def health_check(self) -> bool:
        """Return True if the database is reachable and schema is present."""
        try:
            conn = _get_conn(self._db_path)
            conn.execute("SELECT 1 FROM requests LIMIT 1")
            return True
        except sqlite3.Error:
            return False

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------

    def save_request(
        self,
        request_id:        str,
        chat_response:     Any,                   # ChatResponse Pydantic model
        estimated_cost_usd: Optional[float] = None,
        cost_model_id:     Optional[str]    = None,
        adaptive_stats:    Optional[dict]   = None,   # Phase 10
    ) -> str:
        """
        Persist one inference request and all its attempt records.

        Parameters
        ----------
        request_id:
            UUID string assigned by the caller.
        chat_response:
            The ChatResponse Pydantic model returned by InferenceService.run().
        estimated_cost_usd:
            Aggregate estimated cost for all attempts; None when unavailable.
        cost_model_id:
            Identifier of the pricing model used for the estimate.

        Returns
        -------
        str
            The request_id that was inserted.

        Raises
        ------
        RepositoryError
            On any SQLite failure.
        """
        try:
            conn = _get_conn(self._db_path)
            now  = datetime.now(timezone.utc).isoformat(timespec="milliseconds")

            # Sanitise: convert Pydantic enums to plain strings.
            cr = chat_response

            with conn:   # auto-commit / auto-rollback context manager
                conn.execute(
                    """
                    INSERT INTO requests (
                        request_id, created_at, task_type, complexity,
                        classification_source, initial_route, final_route,
                        provider, model_id, is_mock,
                        prompt_tokens, completion_tokens, total_tokens,
                        provider_latency_ms, total_latency_ms,
                        quality_score, quality_status,
                        escalation_count, escalation_reason,
                        estimated_cost_usd, cost_model_id,
                        baseline_route, adaptive_route, adaptive_applied,
                        adaptive_reason, adaptive_sample_count
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    (
                        request_id,
                        now,
                        str(cr.task_type.value) if cr.task_type else None,
                        str(cr.complexity.value) if cr.complexity else None,
                        cr.classification_source,
                        cr.initial_route,
                        cr.final_route,
                        cr.provider,
                        cr.model_id,
                        1 if cr.is_mock else 0,
                        cr.prompt_tokens,
                        cr.completion_tokens,
                        cr.total_tokens,
                        cr.provider_latency_ms,
                        cr.total_latency_ms,
                        cr.quality_score,
                        cr.quality_status,
                        cr.escalation_count or 0,
                        cr.escalation_reason,
                        estimated_cost_usd,
                        cost_model_id,
                        cr.baseline_route,
                        cr.adaptive_route,
                        (1 if cr.adaptive_applied else 0) if cr.adaptive_applied is not None else None,
                        cr.adaptive_reason,
                        cr.adaptive_sample_count,
                    ),
                )

                # Persist per-attempt rows from attempt_history.
                for attempt in (cr.attempt_history or []):
                    conn.execute(
                        """
                        INSERT INTO attempts (
                            request_id, attempt_number, route, model_id,
                            quality_score, quality_status,
                            prompt_tokens, completion_tokens, total_tokens,
                            latency_ms, is_truncated, error_category,
                            estimated_cost_usd
                        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
                        """,
                        (
                            request_id,
                            attempt.get("attempt"),
                            attempt.get("route"),
                            attempt.get("model_id"),
                            attempt.get("quality_score"),
                            attempt.get("quality_status"),
                            attempt.get("prompt_tokens"),
                            attempt.get("completion_tokens"),
                            attempt.get("total_tokens"),
                            attempt.get("latency_ms"),
                            (
                                1 if attempt.get("is_truncated")
                                else (0 if attempt.get("is_truncated") is False else None)
                            ),
                            # Sanitised error: store type name only, never raw message.
                            _sanitise_error_category(attempt.get("error")),
                            attempt.get("estimated_cost_usd"),
                        ),
                    )

            return request_id

        except sqlite3.Error as exc:
            raise RepositoryError(
                f"Failed to save request: {type(exc).__name__}"
            ) from exc

    def save_feedback(self, request_id: str, rating: str) -> None:
        """
        Persist user feedback for an existing request.

        Parameters
        ----------
        request_id:
            Must reference an existing row in `requests`.
        rating:
            ``"helpful"`` or ``"not_helpful"``.

        Raises
        ------
        RepositoryError
            If the request does not exist, the rating is invalid, or a
            duplicate feedback record already exists for this request.
        """
        if rating not in ("helpful", "not_helpful"):
            raise RepositoryError(
                f"Invalid rating {rating!r}. Must be 'helpful' or 'not_helpful'."
            )
        try:
            conn = _get_conn(self._db_path)
            now  = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
            # Check the request exists first.
            row = conn.execute(
                "SELECT 1 FROM requests WHERE request_id=?", (request_id,)
            ).fetchone()
            if row is None:
                raise RepositoryError(
                    f"Request '{request_id}' not found — cannot attach feedback."
                )
            with conn:
                conn.execute(
                    "INSERT INTO feedback (request_id, created_at, rating) VALUES (?,?,?)",
                    (request_id, now, rating),
                )
        except sqlite3.IntegrityError as exc:
            raise RepositoryError(
                f"Duplicate feedback for request '{request_id}'."
            ) from exc
        except sqlite3.Error as exc:
            raise RepositoryError(
                f"Failed to save feedback: {type(exc).__name__}"
            ) from exc

    # ------------------------------------------------------------------
    # Read operations
    # ------------------------------------------------------------------

    def get_history(
        self,
        limit:   int  = 50,
        offset:  int  = 0,
        is_mock: Optional[bool] = None,
    ) -> list[dict]:
        """
        Return recent inference request rows, newest first.

        Parameters
        ----------
        limit:
            Maximum rows to return (1–200, clamped).
        offset:
            Pagination offset.
        is_mock:
            If True/False, filter to mock or live requests.  None = both.

        Returns
        -------
        list[dict]
            Dicts with the same keys as the `requests` table, plus
            ``rating`` from the feedback table (or None).
        """
        limit = max(1, min(200, limit))
        try:
            conn = _get_conn(self._db_path)
            if is_mock is None:
                rows = conn.execute(
                    """
                    SELECT r.*, f.rating
                    FROM requests r
                    LEFT JOIN feedback f ON r.request_id = f.request_id
                    ORDER BY r.created_at DESC
                    LIMIT ? OFFSET ?
                    """,
                    (limit, offset),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT r.*, f.rating
                    FROM requests r
                    LEFT JOIN feedback f ON r.request_id = f.request_id
                    WHERE r.is_mock = ?
                    ORDER BY r.created_at DESC
                    LIMIT ? OFFSET ?
                    """,
                    (1 if is_mock else 0, limit, offset),
                ).fetchall()
            return [dict(r) for r in rows]
        except sqlite3.Error as exc:
            raise RepositoryError(
                f"Failed to read history: {type(exc).__name__}"
            ) from exc

    def get_analytics_summary(self, is_mock: Optional[bool] = None) -> dict:
        """
        Aggregate statistics across all stored requests.

        Parameters
        ----------
        is_mock:
            None = all requests; True = mock only; False = live only.

        Returns
        -------
        dict
            Keys: total_requests, avg_latency_ms, avg_quality_score,
            total_prompt_tokens, total_completion_tokens, total_tokens,
            missing_token_count (requests where total_tokens IS NULL),
            escalation_rate, quality_pass_rate, estimated_total_cost_usd,
            priced_request_count, route_distribution, model_distribution.
        """
        try:
            conn = _get_conn(self._db_path)
            where, params = _build_mock_filter(is_mock)

            agg = conn.execute(
                f"""
                SELECT
                    COUNT(*)                             AS total_requests,
                    AVG(total_latency_ms)               AS avg_latency_ms,
                    AVG(quality_score)                  AS avg_quality_score,
                    SUM(prompt_tokens)                  AS total_prompt_tokens,
                    SUM(completion_tokens)              AS total_completion_tokens,
                    SUM(total_tokens)                   AS total_tokens,
                    SUM(CASE WHEN total_tokens IS NULL THEN 1 ELSE 0 END)
                                                        AS missing_token_count,
                    SUM(CASE WHEN escalation_count > 0 THEN 1 ELSE 0 END) * 1.0
                        / MAX(COUNT(*), 1)              AS escalation_rate,
                    SUM(CASE WHEN quality_status='pass' THEN 1 ELSE 0 END) * 1.0
                        / MAX(SUM(CASE WHEN quality_status IN ('pass','fail') THEN 1 ELSE 0 END), 1)
                                                        AS quality_pass_rate,
                    SUM(estimated_cost_usd)             AS estimated_total_cost_usd,
                    SUM(CASE WHEN estimated_cost_usd IS NOT NULL THEN 1 ELSE 0 END)
                                                        AS priced_request_count
                FROM requests {where}
                """,
                params,
            ).fetchone()

            route_rows = conn.execute(
                f"SELECT final_route, COUNT(*) AS cnt FROM requests {where} GROUP BY final_route",
                params,
            ).fetchall()

            model_rows = conn.execute(
                f"SELECT model_id, COUNT(*) AS cnt FROM requests "
                f"{where} {'AND' if where else 'WHERE'} model_id IS NOT NULL "
                f"GROUP BY model_id",
                params,
            ).fetchall()

            return {
                "total_requests":          agg["total_requests"] or 0,
                "avg_latency_ms":          agg["avg_latency_ms"],
                "avg_quality_score":       agg["avg_quality_score"],
                "total_prompt_tokens":     agg["total_prompt_tokens"],
                "total_completion_tokens": agg["total_completion_tokens"],
                "total_tokens":            agg["total_tokens"],
                "missing_token_count":     agg["missing_token_count"] or 0,
                "escalation_rate":         agg["escalation_rate"],
                "quality_pass_rate":       agg["quality_pass_rate"],
                "estimated_total_cost_usd": agg["estimated_total_cost_usd"],
                "priced_request_count":    agg["priced_request_count"] or 0,
                "route_distribution":      {r["final_route"]: r["cnt"] for r in route_rows if r["final_route"]},
                "model_distribution":      {r["model_id"]: r["cnt"] for r in model_rows},
            }
        except sqlite3.Error as exc:
            raise RepositoryError(
                f"Failed to compute analytics: {type(exc).__name__}"
            ) from exc

    def get_model_stats(self, is_mock: Optional[bool] = None) -> list[dict]:
        """Per-model aggregated stats."""
        try:
            conn = _get_conn(self._db_path)
            where, params = _build_mock_filter(is_mock)
            rows = conn.execute(
                f"""
                SELECT
                    model_id,
                    COUNT(*) AS request_count,
                    AVG(total_latency_ms) AS avg_latency_ms,
                    SUM(total_tokens) AS total_tokens,
                    SUM(estimated_cost_usd) AS estimated_cost_usd,
                    AVG(quality_score) AS avg_quality_score
                FROM requests {where}
                {'AND' if where else 'WHERE'} model_id IS NOT NULL
                GROUP BY model_id
                ORDER BY request_count DESC
                """,
                params,
            ).fetchall()
            return [dict(r) for r in rows]
        except sqlite3.Error as exc:
            raise RepositoryError(
                f"Failed to read model stats: {type(exc).__name__}"
            ) from exc

    def get_request(self, request_id: str) -> Optional[dict]:
        """Return a single request row or None."""
        try:
            conn = _get_conn(self._db_path)
            row = conn.execute(
                "SELECT * FROM requests WHERE request_id=?", (request_id,)
            ).fetchone()
            return dict(row) if row else None
        except sqlite3.Error as exc:
            raise RepositoryError(
                f"Failed to read request: {type(exc).__name__}"
            ) from exc

    def total_request_count(self) -> int:
        """Fast row count without loading full rows."""
        try:
            conn = _get_conn(self._db_path)
            return conn.execute("SELECT COUNT(*) FROM requests").fetchone()[0]
        except sqlite3.Error:
            return 0

    # ------------------------------------------------------------------
    # Phase 10 — adaptive routing statistics
    # ------------------------------------------------------------------

    def get_route_stats(
        self,
        task_type:    Optional[str] = None,
        complexity:   Optional[str] = None,
        window_days:  int = 30,
    ) -> dict[str, dict]:
        """
        Historical per-route statistics for adaptive routing decisions.

        Groups LIVE (non-mock), non-error INITIAL attempts (attempt_number = 1)
        by route, optionally restricted to a task type and complexity tier,
        within the last ``window_days`` days (UTC timestamp filter).

        Attempt-level attribution: only initial attempts (attempt_number = 1)
        contribute to quality and latency statistics, so that a route's stats
        reflect what happens when a request STARTS on that route.  Escalation
        attempts (attempt_number > 1) are a different query population — a
        request that already failed quality on a lower tier — and are excluded
        from the promotion comparison.  Final-response user feedback is joined
        via the request's final_route.

        Returns
        -------
        dict mapping route name → {
            sample_count, quality_pass_rate, avg_quality_score,
            avg_latency_ms, escalation_rate, helpful_rate,
            feedback_count, avg_cost_usd, priced_count,
            escalation_attempt_count (informational, excluded from quality stats)
        }
        Routes with zero qualifying observations are omitted.
        """
        try:
            conn = _get_conn(self._db_path)
            filters  = ["r.is_mock = 0", "a.attempt_number = 1"]
            params: list = []

            if task_type:
                filters.append("r.task_type = ?")
                params.append(task_type)
            if complexity:
                filters.append("r.complexity = ?")
                params.append(complexity)

            where = " AND ".join(filters)

            rows = conn.execute(
                f"""
                SELECT
                    a.route                          AS route,
                    COUNT(*)                         AS sample_count,
                    SUM(CASE WHEN a.quality_status = 'pass' THEN 1 ELSE 0 END) * 1.0
                        / MAX(SUM(CASE WHEN a.quality_status IN ('pass','fail') THEN 1 ELSE 0 END), 1)
                                                     AS quality_pass_rate,
                    AVG(a.quality_score)             AS avg_quality_score,
                    AVG(a.latency_ms)                AS avg_latency_ms,
                    AVG(a.estimated_cost_usd)        AS avg_cost_usd,
                    SUM(CASE WHEN a.estimated_cost_usd IS NOT NULL THEN 1 ELSE 0 END)
                                                     AS priced_count
                FROM attempts a
                JOIN requests r ON r.request_id = a.request_id
                WHERE {where}
                  AND a.error_category IS NULL
                  AND r.created_at >= datetime('now', ?)
                GROUP BY a.route
                """,
                [*params, f"-{window_days} days"],
            ).fetchall()

            result: dict[str, dict] = {}
            for row in rows:
                result[row["route"]] = {
                    "sample_count":       row["sample_count"],
                    "quality_pass_rate":  row["quality_pass_rate"],
                    "avg_quality_score":   row["avg_quality_score"],
                    "avg_latency_ms":      row["avg_latency_ms"],
                    "avg_cost_usd":        row["avg_cost_usd"],
                    "priced_count":        row["priced_count"],
                }

            # Informational: escalation-attempt counts per route (attempt_number > 1),
            # kept separate so callers can see the split but the promotion
            # comparison uses initial attempts only.
            esc_rows = conn.execute(
                f"""
                SELECT a.route AS route, COUNT(*) AS esc_count
                FROM attempts a
                JOIN requests r ON r.request_id = a.request_id
                WHERE r.is_mock = 0
                  AND a.attempt_number > 1
                  AND a.error_category IS NULL
                  AND r.created_at >= datetime('now', ?)
                GROUP BY a.route
                """,
                (f"-{window_days} days",),
            ).fetchall()
            for row in esc_rows:
                if row["route"] in result:
                    result[row["route"]]["escalation_attempt_count"] = row["esc_count"]

            # Enrich with request-level escalation rate and feedback per route
            # (feedback applies to the FINAL route only).
            fb_where_parts = ["r.is_mock = 0", "r.created_at >= datetime('now', ?)"]
            fb_params: list = [f"-{window_days} days"]
            if task_type:
                fb_where_parts.append("r.task_type = ?")
                fb_params.append(task_type)
            if complexity:
                fb_where_parts.append("r.complexity = ?")
                fb_params.append(complexity)
            fb_where = " AND ".join(fb_where_parts)

            fb_rows = conn.execute(
                f"""
                SELECT
                    r.final_route                   AS route,
                    SUM(CASE WHEN r.escalation_count > 0 THEN 1 ELSE 0 END) * 1.0
                        / MAX(COUNT(*), 1)          AS escalation_rate,
                    AVG(CASE WHEN f.rating = 'helpful' THEN 1.0
                              WHEN f.rating = 'not_helpful' THEN 0.0 END)
                                                     AS helpful_rate,
                    COUNT(f.id)                     AS feedback_count
                FROM requests r
                LEFT JOIN feedback f ON f.request_id = r.request_id
                WHERE {fb_where}
                GROUP BY r.final_route
                """,
                fb_params,
            ).fetchall()
            for row in fb_rows:
                entry = result.setdefault(row["route"], {
                    "sample_count": 0, "quality_pass_rate": None,
                    "avg_quality_score": None, "avg_latency_ms": None,
                    "avg_cost_usd": None, "priced_count": 0,
                })
                entry["escalation_rate"] = row["escalation_rate"]
                entry["helpful_rate"]    = row["helpful_rate"]
                entry["feedback_count"]  = row["feedback_count"]

            return result
        except sqlite3.Error as exc:
            raise RepositoryError(
                f"Failed to compute route stats: {type(exc).__name__}"
            ) from exc

    def get_adaptive_summary(self, window_days: int = 30) -> dict:
        """
        Summary of adaptive routing activity for the analytics endpoint.

        Returns
        -------
        dict with keys: adaptive_decision_count, promotion_count,
        promotion_rate, route_stats (all-task aggregate), cold_start
        (True when no live observations exist), feedback_stats.
        """
        try:
            conn = _get_conn(self._db_path)
            agg = conn.execute(
                """
                SELECT
                    COUNT(*)                                                  AS total_live,
                    SUM(CASE WHEN adaptive_applied = 1 THEN 1 ELSE 0 END)  AS promotion_count,
                    SUM(CASE WHEN adaptive_applied = 0 THEN 1 ELSE 0 END)  AS baseline_kept
                FROM requests
                WHERE is_mock = 0
                """
            ).fetchone()

            feedback = conn.execute(
                """
                SELECT
                    COUNT(*)                                            AS feedback_count,
                    SUM(CASE WHEN rating = 'helpful' THEN 1 ELSE 0 END) AS helpful_count,
                    SUM(CASE WHEN rating = 'not_helpful' THEN 1 ELSE 0 END) AS not_helpful_count
                FROM feedback
                """
            ).fetchone()

            total_live = agg["total_live"] or 0
            promotions = agg["promotion_count"] or 0

            # Per task_type × route quality for the dashboard section
            task_rows = conn.execute(
                """
                SELECT
                    r.task_type,
                    a.route,
                    COUNT(*)                        AS n,
                    AVG(a.quality_score)            AS avg_quality,
                    AVG(a.latency_ms)               AS avg_latency
                FROM attempts a
                JOIN requests r ON r.request_id = a.request_id
                WHERE r.is_mock = 0 AND a.error_category IS NULL
                GROUP BY r.task_type, a.route
                """
            ).fetchall()

            task_performance = {}
            for row in task_rows:
                tt = row["task_type"] or "unknown"
                task_performance.setdefault(tt, {})[row["route"]] = {
                    "n": row["n"],
                    "avg_quality": row["avg_quality"],
                    "avg_latency_ms": row["avg_latency"],
                }

            return {
                "adaptive_decision_count": total_live,
                "promotion_count":         promotions,
                "promotion_rate":          (promotions / total_live) if total_live else None,
                "cold_start":              total_live < 10,   # fewer than 10 live obs
                "feedback_stats": {
                    "total":            feedback["feedback_count"] or 0,
                    "helpful":          feedback["helpful_count"] or 0,
                    "not_helpful":      feedback["not_helpful_count"] or 0,
                },
                "task_route_performance": task_performance,
                "note": (
                    "Promotion rate counts requests where adaptive routing "
                    "changed the initial route. Statistics are heuristic "
                    "estimates, not proven causal improvements."
                ),
            }
        except sqlite3.Error as exc:
            raise RepositoryError(
                f"Failed to compute adaptive summary: {type(exc).__name__}"
            ) from exc


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sanitise_error_category(error_msg: Optional[str]) -> Optional[str]:
    """
    Map a raw error message to a safe, non-sensitive category string.

    Returns None when there is no error.  Never stores the raw message
    (which might contain partial credentials or PII).
    """
    if not error_msg:
        return None
    msg = error_msg.lower()
    if "authentication" in msg or "api_key" in msg or "unauthorized" in msg:
        return "authentication_error"
    if "rate limit" in msg or "rate_limit" in msg:
        return "rate_limit_error"
    if "timeout" in msg or "timed out" in msg:
        return "timeout_error"
    if "not found" in msg:
        return "model_not_found"
    if "connection" in msg or "connect" in msg or "network" in msg:
        return "connection_error"
    if "safety" in msg or "content policy" in msg or "refus" in msg:
        return "safety_refusal"
    return "provider_error"


def _build_mock_filter(is_mock: Optional[bool]) -> tuple[str, tuple]:
    """Return (WHERE clause, params) for mock/live filtering."""
    if is_mock is None:
        return "", ()
    return "WHERE is_mock = ?", (1 if is_mock else 0,)


def new_request_id() -> str:
    """Generate a UUID4 request identifier."""
    return str(uuid.uuid4())
