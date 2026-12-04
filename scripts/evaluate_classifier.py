"""
Comparative Evaluation Script – NeuroRoute Phase 7B.

Evaluates BOTH the existing heuristic classifier and the trained ML
classifier on data/independent_eval.csv (60 queries, entirely outside the
training and tuning pipeline).

Reports actual metrics — no fabrication.  If the ML model performs worse
than the heuristic, that is accurately reported.

Usage::

    python scripts/evaluate_classifier.py
"""

import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.ml.classifier import ComplexityClassifier
from backend.router.analyzer import QueryAnalyzer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

ROOT         = Path(__file__).resolve().parent.parent
EVAL_PATH    = ROOT / "data" / "independent_eval.csv"
ARTIFACT     = ROOT / "models" / "complexity_classifier.joblib"
CLASSES      = ["LOW", "MEDIUM", "HIGH"]
MAX_EXAMPLES = 5   # misclassified examples to show per model


def load_eval() -> tuple[list[str], list[str]]:
    with open(EVAL_PATH, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    return [r["query"] for r in rows], [r["complexity"] for r in rows]


def eval_ml(queries: list[str]) -> tuple[list[str], float]:
    clf = ComplexityClassifier(model_path=ARTIFACT).load()
    t0 = time.perf_counter()
    preds = [clf.predict(q)["predicted_complexity"] for q in queries]
    ms = (time.perf_counter() - t0) / len(queries) * 1000
    return preds, ms


def eval_heuristic(queries: list[str]) -> tuple[list[str], float]:
    analyzer = QueryAnalyzer()
    t0 = time.perf_counter()
    preds = [analyzer.analyze(q).complexity.value for q in queries]
    ms = (time.perf_counter() - t0) / len(queries) * 1000
    return preds, ms


def print_metrics(name: str, y_true, y_pred, latency_ms: float) -> None:
    acc = accuracy_score(y_true, y_pred)
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASSES, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    per_p, per_r, per_f, per_s = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASSES, average=None, zero_division=0
    )
    print(f"\n{'='*55}")
    print(f"  {name}")
    print(f"{'='*55}")
    print(f"  Accuracy:        {acc:.3f}")
    print(f"  Macro Precision: {p:.3f}")
    print(f"  Macro Recall:    {r:.3f}")
    print(f"  Macro F1:        {f:.3f}")
    print(f"  Avg latency:     {latency_ms:.4f} ms/query")
    print(f"\n  Per-class:")
    for i, cls in enumerate(CLASSES):
        print(f"    {cls:8s}: P={per_p[i]:.3f}  R={per_r[i]:.3f}  "
              f"F1={per_f[i]:.3f}  n={per_s[i]}")
    print(f"\n  Confusion matrix (rows=actual LOW/MED/HIGH):")
    for row in cm:
        print(f"    {list(row)}")


def print_misclassified(
    name: str,
    queries: list[str],
    y_true: list[str],
    y_pred: list[str],
    n: int = MAX_EXAMPLES,
) -> None:
    errors = [
        (q, t, p) for q, t, p in zip(queries, y_true, y_pred) if t != p
    ]
    if not errors:
        print(f"\n  {name}: no misclassifications on this dataset 🎉")
        return
    print(f"\n  {name} — first {min(n, len(errors))} misclassified examples")
    print(f"  (total errors: {len(errors)} / {len(queries)})")
    for q, true, pred in errors[:n]:
        snippet = q[:70] + ("…" if len(q) > 70 else "")
        print(f"    actual={true:6s} pred={pred:6s}  \"{snippet}\"")


def main() -> None:
    print("=" * 55)
    print("  NeuroRoute Phase 7B — Independent Evaluation")
    print("=" * 55)

    if not EVAL_PATH.exists():
        sys.exit(f"Independent eval dataset not found: {EVAL_PATH}")
    if not ARTIFACT.exists():
        sys.exit(f"Model artifact not found: {ARTIFACT}\nRun scripts/train_classifier.py first.")

    queries, y_true = load_eval()
    print(f"\nEvaluation dataset: {len(queries)} queries (never in training/validation)")

    ml_preds,        ml_ms        = eval_ml(queries)
    heuristic_preds, heuristic_ms = eval_heuristic(queries)

    print_metrics("ML Classifier  (TF-IDF + LogisticRegression)", y_true, ml_preds, ml_ms)
    print_metrics("Heuristic Classifier  (rule-based)",           y_true, heuristic_preds, heuristic_ms)

    print("\n--- Misclassified examples ---")
    print_misclassified("ML Classifier",        queries, y_true, ml_preds)
    print_misclassified("Heuristic Classifier", queries, y_true, heuristic_preds)

    ml_acc  = accuracy_score(y_true, ml_preds)
    h_acc   = accuracy_score(y_true, heuristic_preds)
    print(f"\n{'='*55}")
    print(f"  Summary: ML={ml_acc:.3f}  Heuristic={h_acc:.3f}")
    if ml_acc >= h_acc:
        print("  ML classifier matches or improves on heuristic.")
    else:
        gap = h_acc - ml_acc
        print(f"  Heuristic classifier leads by {gap:.3f} accuracy points.")
        print("  This result is accurate — no fabrication.")
    print(f"{'='*55}")


if __name__ == "__main__":
    main()
