"""
Dataset validator – NeuroRoute Phase 7A.

Checks data/query_complexity.csv for:
- exact expected row count (600)
- class balance (200 / 200 / 200)
- no missing values in any column
- no duplicate or case-insensitively normalized duplicate queries
- complexity labels restricted to LOW / MEDIUM / HIGH
- task_type labels within the seven valid categories
- excluded demo queries absent (exact + 0.9-similarity paraphrase check)
- length-extremes present (short HIGH, long LOW) — reported, not enforced

Exit code 0 when the dataset is valid; non-zero with a message otherwise.

Usage::

    python scripts/validate_dataset.py [path/to/csv]
"""

import csv
import difflib
import sys
from collections import Counter
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "data" / "query_complexity.csv"

EXPECTED_TOTAL  = 600
EXPECTED_PER_CLASS = 200
VALID_COMPLEXITY = {"LOW", "MEDIUM", "HIGH"}
VALID_TASK_TYPES = {
    "factual", "explanation", "summarization",
    "coding", "mathematics", "reasoning", "general",
}

# Manual Swagger demonstration queries — must not appear.
EXCLUDED_QUERIES = [
    "What is RAM?",
    "What is TCP?",
    "Explain how neural networks work.",
    "Compare CNN, RNN and Transformers with mathematical reasoning.",
    "Explain how HTTP works.",
    "Who invented Python?",
    "What is the capital of France?",
    "Explain how a transformer model works.",
    "What is a compiler?",
]


def normalize(query: str) -> str:
    """Lower-case and collapse whitespace for duplicate detection."""
    return " ".join(query.lower().split())


def too_close(query: str, excluded: str, threshold: float = 0.9) -> bool:
    return difflib.SequenceMatcher(
        None, normalize(query), normalize(excluded)
    ).ratio() >= threshold


def validate(path: Path) -> list[str]:
    """
    Run all checks; return a list of error messages (empty = valid).
    """
    errors: list[str] = []

    if not path.exists():
        return [f"Dataset file not found: {path}"]

    with open(path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or [
            f.strip() for f in reader.fieldnames
        ] != ["query", "complexity", "task_type"]:
            errors.append(
                f"Unexpected columns: {reader.fieldnames} "
                "(expected ['query', 'complexity', 'task_type'])"
            )
            return errors
        rows = list(reader)

    # --- Row count -----------------------------------------------------
    if len(rows) != EXPECTED_TOTAL:
        errors.append(f"Row count is {len(rows)}, expected {EXPECTED_TOTAL}.")

    # --- Missing values --------------------------------------------------
    for i, row in enumerate(rows, start=2):
        for col in ("query", "complexity", "task_type"):
            val = (row.get(col) or "").strip()
            if not val:
                errors.append(f"Row {i}: empty value in column '{col}'.")
                break

    # --- Valid labels -----------------------------------------------------
    for i, row in enumerate(rows, start=2):
        if row["complexity"] not in VALID_COMPLEXITY:
            errors.append(
                f"Row {i}: invalid complexity '{row['complexity']}'."
            )
        if row["task_type"] not in VALID_TASK_TYPES:
            errors.append(
                f"Row {i}: invalid task_type '{row['task_type']}'."
            )

    # --- Class balance ----------------------------------------------------
    counts = Counter(r["complexity"] for r in rows)
    for tier in sorted(VALID_COMPLEXITY):
        actual = counts.get(tier, 0)
        if actual != EXPECTED_PER_CLASS:
            errors.append(
                f"Class imbalance: '{tier}' has {actual} rows, "
                f"expected {EXPECTED_PER_CLASS}."
            )

    # --- Duplicates -------------------------------------------------------
    seen: dict[str, int] = {}
    for i, row in enumerate(rows, start=2):
        key = normalize(row["query"])
        if key in seen:
            errors.append(
                f"Row {i}: duplicate query (first seen at row {seen[key]})."
            )
        else:
            seen[key] = i

    # --- Excluded demo queries ---------------------------------------------
    for i, row in enumerate(rows, start=2):
        for ex in EXCLUDED_QUERIES:
            if too_close(row["query"], ex):
                errors.append(
                    f"Row {i}: query is a near-duplicate of the excluded "
                    f"demo query {ex!r}."
                )
                break

    return errors


def report(path: Path) -> dict:
    """Compute summary statistics (does not validate)."""
    with open(path, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))

    def words(r): return len(r["query"].split())

    low  = [words(r) for r in rows if r["complexity"] == "LOW"]
    med  = [words(r) for r in rows if r["complexity"] == "MEDIUM"]
    high = [words(r) for r in rows if r["complexity"] == "HIGH"]

    stats = {
        "total":       len(rows),
        "per_class":  dict(Counter(r["complexity"] for r in rows)),
        "task_types": dict(Counter(r["task_type"] for r in rows)),
        "length": {
            "LOW":    {"min": min(low),  "max": max(low)},
            "MEDIUM": {"min": min(med),  "max": max(med)},
            "HIGH":   {"min": min(high), "max": max(high)},
        },
    }
    return stats


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PATH

    errors = validate(path)

    if errors:
        print(f"INVALID dataset: {path}")
        for err in errors:
            print(f"  ✗ {err}")
        sys.exit(1)

    stats = report(path)
    print(f"VALID dataset: {path}")
    print(f"  total rows:        {stats['total']}")
    print(f"  per class:         {stats['per_class']}")
    print(f"  task types:        {stats['task_types']}")
    print(f"  word-count range:  {stats['length']}")
    sys.exit(0)


if __name__ == "__main__":
    main()
