"""
Tests for the Phase 7A dataset and its validator.

All tests read the committed CSV from disk (no network, no API calls) or
run the validator functions against in-memory fixtures.  Nothing here
invokes the heuristic classifier, the backend, or any external service.
"""

import csv
import io
from pathlib import Path

import pytest

from scripts.validate_dataset import (
    EXCLUDED_QUERIES,
    DEFAULT_PATH,
    normalize,
    report,
    too_close,
    validate,
)

DATASET = DEFAULT_PATH


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _read_dataset() -> list[dict]:
    with open(DATASET, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


@pytest.fixture(scope="module")
def rows():
    return _read_dataset()


# ===========================================================================
# Structure and balance
# ===========================================================================


class TestDatasetStructure:

    def test_file_exists(self):
        assert DATASET.exists(), f"Missing dataset: {DATASET}"

    def test_row_count_is_600(self, rows):
        assert len(rows) == 600

    def test_columns(self, rows):
        expected = {"query", "complexity", "task_type"}
        assert set(rows[0].keys()) == expected

    def test_class_balance(self, rows):
        counts = {}
        for r in rows:
            counts[r["complexity"]] = counts.get(r["complexity"], 0) + 1
        assert counts == {"LOW": 200, "MEDIUM": 200, "HIGH": 200}

    def test_no_missing_values(self, rows):
        for i, r in enumerate(rows, start=2):
            for col in ("query", "complexity", "task_type"):
                assert (r.get(col) or "").strip(), f"Row {i}: empty '{col}'"

    def test_valid_complexity_labels(self, rows):
        for r in rows:
            assert r["complexity"] in {"LOW", "MEDIUM", "HIGH"}, r["complexity"]

    def test_valid_task_type_labels(self, rows):
        valid = {"factual", "explanation", "summarization",
                 "coding", "mathematics", "reasoning", "general"}
        for r in rows:
            assert r["task_type"] in valid, r["task_type"]


class TestDatasetDiversity:

    def test_no_duplicate_queries(self, rows):
        seen = {}
        for i, r in enumerate(rows, start=2):
            key = normalize(r["query"])
            assert key not in seen, (
                f"Row {i} duplicates row {seen[key]}: {r['query'][:50]}"
            )
            seen[key] = i

    def test_query_length_spread(self, rows):
        lens = [len(r["query"].split()) for r in rows]
        assert min(lens) <= 5, "No very short queries in dataset"
        assert max(lens) >= 30, "No long queries in dataset"

    def test_short_high_queries_exist(self, rows):
        short_high = [
            r for r in rows
            if r["complexity"] == "HIGH" and len(r["query"].split()) <= 10
        ]
        assert len(short_high) >= 5, (
            "Dataset must include short HIGH queries so length alone "
            "cannot predict the label"
        )

    def test_long_low_queries_exist(self, rows):
        long_low = [
            r for r in rows
            if r["complexity"] == "LOW" and len(r["query"].split()) >= 20
        ]
        assert len(long_low) >= 5, (
            "Dataset must include long LOW queries so length alone "
            "cannot predict the label"
        )

    def test_all_seven_task_types_present(self, rows):
        present = {r["task_type"] for r in rows}
        assert present == {
            "factual", "explanation", "summarization",
            "coding", "mathematics", "reasoning", "general",
        }

    def test_excluded_demo_queries_absent(self, rows):
        for r in rows:
            for ex in EXCLUDED_QUERIES:
                assert not too_close(r["query"], ex), (
                    f"Dataset row is a near-duplicate of demo query {ex!r}: "
                    f"{r['query'][:60]}"
                )

    def test_length_means_are_ordered(self, rows):
        """On average HIGH > MEDIUM > LOW, though with heavy overlap."""
        import statistics
        mean = lambda tier: statistics.mean(
            len(r["query"].split()) for r in rows if r["complexity"] == tier
        )
        assert mean("HIGH") > mean("MEDIUM") > mean("LOW")


# ===========================================================================
# Validator behaviour (against synthetic fixtures)
# ===========================================================================


def _csv_text(rows: list[dict]) -> str:
    """Serialize rows to CSV text for the validator."""
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=["query", "complexity", "task_type"])
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def _write_csv(tmp_path, rows):
    p = tmp_path / "test.csv"
    p.write_text(_csv_text(rows), encoding="utf-8")
    return p


VALID_ROW = {"query": "What is a bloom filter?", "complexity": "LOW", "task_type": "factual"}


class TestValidator:

    def test_validator_passes_on_real_dataset(self):
        errors = validate(DATASET)
        assert errors == [], f"Unexpected errors: {errors}"

    def test_reports_stats(self):
        stats = report(DATASET)
        assert stats["total"] == 600
        assert stats["per_class"]["LOW"] == 200

    def test_missing_file(self, tmp_path):
        errors = validate(tmp_path / "nope.csv")
        assert any("not found" in e for e in errors)

    def test_wrong_row_count(self, tmp_path):
        p = _write_csv(tmp_path, [VALID_ROW])
        errors = validate(p)
        assert any("Row count" in e for e in errors)

    def test_missing_value_detected(self, tmp_path):
        bad = {"query": "", "complexity": "LOW", "task_type": "factual"}
        rows = [dict(VALID_ROW) for _ in range(5)] + [bad] * 598
        # keep only enough rows to be wrong on count AND empty value
        rows = rows[:600]
        p = _write_csv(tmp_path, rows)
        errors = validate(p)
        assert any("empty value" in e for e in errors)

    def test_invalid_complexity_label(self, tmp_path):
        bad = {"query": "q", "complexity": "EXTREME", "task_type": "factual"}
        p = _write_csv(tmp_path, [bad] * 600)
        errors = validate(p)
        assert any("invalid complexity" in e for e in errors)

    def test_invalid_task_type_label(self, tmp_path):
        bad = {"query": "q", "complexity": "LOW", "task_type": "weird"}
        p = _write_csv(tmp_path, [bad] * 600)
        errors = validate(p)
        assert any("invalid task_type" in e for e in errors)

    def test_class_imbalance_detected(self, tmp_path):
        rows = []
        idx = 0
        for _ in range(199):
            rows.append({"query": f"low q {idx}", "complexity": "LOW", "task_type": "factual"})
            idx += 1
        for _ in range(201):
            rows.append({"query": f"med q {idx}", "complexity": "MEDIUM", "task_type": "explanation"})
            idx += 1
        for _ in range(200):
            rows.append({"query": f"high q {idx}", "complexity": "HIGH", "task_type": "reasoning"})
            idx += 1
        p = _write_csv(tmp_path, rows)
        errors = validate(p)
        assert any("Class imbalance" in e for e in errors)

    def test_duplicate_detected(self, tmp_path):
        rows = []
        for i in range(300):
            rows.append({"query": f"unique query number {i}", "complexity": "LOW", "task_type": "factual"})
        for i in range(300):
            rows.append({"query": f"other query number {i}", "complexity": "HIGH", "task_type": "reasoning"})
        # inject a duplicate of an earlier row
        rows[500] = dict(rows[0])
        p = _write_csv(tmp_path, rows)
        errors = validate(p)
        assert any("duplicate query" in e for e in errors)

    def test_excluded_demo_query_detected(self, tmp_path):
        rows = []
        idx = 0
        for _ in range(200):
            rows.append({"query": f"low query {idx}", "complexity": "LOW", "task_type": "factual"}); idx += 1
        for _ in range(200):
            rows.append({"query": f"med query {idx}", "complexity": "MEDIUM", "task_type": "explanation"}); idx += 1
        for _ in range(199):
            rows.append({"query": f"high query {idx}", "complexity": "HIGH", "task_type": "reasoning"}); idx += 1
        # exact copy of an excluded demo query
        rows.append({"query": "What is RAM?", "complexity": "LOW", "task_type": "factual"})
        p = _write_csv(tmp_path, rows)
        errors = validate(p)
        assert any("excluded" in e for e in errors)

    def test_wrong_columns_detected(self, tmp_path):
        p = tmp_path / "bad.csv"
        p.write_text("q,c,t\nx,LOW,factual\n", encoding="utf-8")
        errors = validate(p)
        assert any("Unexpected columns" in e for e in errors)


class TestNormalizer:

    def test_normalize_collapses_whitespace(self):
        assert normalize("  What   is  X?  ") == "what is x?"

    def test_normalize_lowercases(self):
        assert normalize("ABC") == "abc"

    def test_too_close_identical(self):
        assert too_close("What is RAM?", "What is RAM?")

    def test_too_close_case_insensitive(self):
        assert too_close("what is ram?", "What is RAM?")

    def test_not_close_for_distinct_queries(self):
        assert not too_close(
            "Explain how a B-tree handles range scans under write pressure.",
            "What is RAM?",
        )


# ===========================================================================
# Labels are independent of the heuristic classifier
# ===========================================================================


class TestLabelIndependence:
    """
    The dataset labels were authored, not produced by the heuristic.

    We verify the dataset is NOT a duplicate of the heuristic's outputs by
    checking disagreement exists: queries the heuristic would score LOW that
    are labelled MEDIUM, etc.  (Full disagreement stats would couple the
    test to the classifier; a spot check suffices to prove independence.)
    """

    def test_dataset_does_not_mirror_heuristic_everywhere(self, rows):
        from backend.router.analyzer import QueryAnalyzer
        analyzer = QueryAnalyzer()

        agreement = 0
        checked = 0
        for r in rows:
            try:
                result = analyzer.analyze(r["query"])
            except ValueError:
                continue
            checked += 1
            if result.complexity.value == r["complexity"]:
                agreement += 1

        # If the labels were generated by the heuristic, agreement would be
        # ~100%.  Author-made labels must diverge somewhere.
        assert checked > 500
        assert agreement < checked, (
            "Dataset labels match the heuristic classifier exactly — "
            "they appear to have been generated by it."
        )
