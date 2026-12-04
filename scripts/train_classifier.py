"""
ML Complexity Classifier Training Script – NeuroRoute Phase 7B.

Trains a TF-IDF + Logistic Regression pipeline on data/query_complexity.csv
and writes the artifact to models/complexity_classifier.joblib together with
models/training_metrics.json.

Split strategy
--------------
Template-concentrated queries share a sentence frame and must stay in one
split to prevent data leakage.  We use GroupShuffleSplit with the group ids
produced by scripts.generate_dataset.query_group_map():

  70 % training  |  15 % validation  |  15 % test  (approximate, group-aware)

The vectorizer is fitted ONLY on training data.  Validation is used for
confidence threshold selection.  The test set is never touched during
hyperparameter search.

Usage::

    python scripts/train_classifier.py
    # writes models/complexity_classifier.joblib
    # writes models/training_metrics.json
"""

import csv
import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.generate_dataset import query_group_map

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH   = ROOT / "data" / "query_complexity.csv"
MODELS_DIR  = ROOT / "models"
ARTIFACT    = MODELS_DIR / "complexity_classifier.joblib"
METRICS_OUT = MODELS_DIR / "training_metrics.json"

RANDOM_SEED = 42
CLASSES     = ["LOW", "MEDIUM", "HIGH"]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_dataset() -> tuple[list[str], list[str], list[str]]:
    """Return (queries, labels, groups)."""
    group_map = query_group_map()
    queries, labels, groups = [], [], []
    with open(DATA_PATH, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            q = row["query"].strip()
            queries.append(q)
            labels.append(row["complexity"].strip())
            groups.append(group_map.get(" ".join(q.lower().split()), f"unk:{q[:20]}"))
    return queries, labels, groups


# ---------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------

def group_aware_split(
    queries: list[str],
    labels: list[str],
    groups: list[str],
) -> tuple[list[int], list[int], list[int]]:
    """
    Return (train_idx, val_idx, test_idx).

    Uses StratifiedGroupKFold (7-fold ≈ 85/15) for the outer split, keeping
    template-group siblings in one split while preserving class balance as
    closely as possible.  The first fold's test becomes the held-out test set.
    Within the remaining 85%, a second 6-fold provides the validation fold.
    """
    from sklearn.model_selection import StratifiedGroupKFold
    X = np.arange(len(queries))
    y = np.array(labels)
    g = np.array(groups)

    # Outer: ~85/15
    outer = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=RANDOM_SEED)
    trainval_idx, test_idx = next(outer.split(X, y, g))

    # Inner: within 85%, take ~1/6 ≈ 17.6% → ~15% of total as val
    y_tv = y[trainval_idx]
    g_tv = g[trainval_idx]
    inner = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=RANDOM_SEED)
    rel_train, rel_val = next(inner.split(trainval_idx, y_tv, g_tv))

    train_idx = trainval_idx[rel_train]
    val_idx   = trainval_idx[rel_val]

    return train_idx.tolist(), val_idx.tolist(), test_idx.tolist()


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def build_pipeline() -> Pipeline:
    """TF-IDF (unigrams+bigrams) → LogisticRegression (multinomial)."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            analyzer       = "word",
            ngram_range    = (1, 2),
            max_features   = 20_000,
            sublinear_tf   = True,
            min_df         = 2,
        )),
        ("clf", LogisticRegression(
            solver         = "lbfgs",
            C              = 1.0,
            max_iter       = 1000,
            random_state   = RANDOM_SEED,
            class_weight   = "balanced",
        )),
    ])


# ---------------------------------------------------------------------------
# Metrics helper
# ---------------------------------------------------------------------------

def eval_metrics(pipeline: Pipeline, X: list[str], y: list[str]) -> dict:
    """Compute all requested metrics on (X, y)."""
    t0 = time.perf_counter()
    y_pred = pipeline.predict(X)
    elapsed = time.perf_counter() - t0
    latency_ms = (elapsed / max(len(X), 1)) * 1000

    acc = float(accuracy_score(y, y_pred))
    p, r, f, _ = precision_recall_fscore_support(
        y, y_pred, labels=CLASSES, average="macro", zero_division=0
    )
    cm = confusion_matrix(y, y_pred, labels=CLASSES).tolist()

    per_class_p, per_class_r, per_class_f, per_class_s = precision_recall_fscore_support(
        y, y_pred, labels=CLASSES, average=None, zero_division=0
    )

    return {
        "accuracy":        acc,
        "macro_precision": float(p),
        "macro_recall":    float(r),
        "macro_f1":        float(f),
        "avg_latency_ms":  round(latency_ms, 4),
        "per_class": {
            cls: {
                "precision": float(per_class_p[i]),
                "recall":    float(per_class_r[i]),
                "f1":        float(per_class_f[i]),
                "support":   int(per_class_s[i]),
            }
            for i, cls in enumerate(CLASSES)
        },
        "confusion_matrix": cm,
        "n_samples": len(X),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("NeuroRoute Phase 7B — Complexity Classifier Training")
    print("=" * 60)

    queries, labels, groups = load_dataset()
    print(f"\nDataset loaded: {len(queries)} rows")

    train_idx, val_idx, test_idx = group_aware_split(queries, labels, groups)
    X_train = [queries[i] for i in train_idx]
    y_train = [labels[i]  for i in train_idx]
    X_val   = [queries[i] for i in val_idx]
    y_val   = [labels[i]  for i in val_idx]
    X_test  = [queries[i] for i in test_idx]
    y_test  = [labels[i]  for i in test_idx]

    from collections import Counter
    print(f"\nSplit sizes:")
    print(f"  train: {len(X_train)}  {dict(Counter(y_train))}")
    print(f"  val:   {len(X_val)}   {dict(Counter(y_val))}")
    print(f"  test:  {len(X_test)}  {dict(Counter(y_test))}")

    # Confirm no index overlap
    assert not set(train_idx) & set(val_idx),  "Train/val overlap!"
    assert not set(train_idx) & set(test_idx), "Train/test overlap!"
    assert not set(val_idx)   & set(test_idx), "Val/test overlap!"

    # Build and fit — vectorizer sees ONLY training data
    print("\nTraining pipeline…")
    t0 = time.perf_counter()
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    print(f"  Training time: {time.perf_counter() - t0:.2f}s")

    print("\n--- Validation metrics ---")
    val_m = eval_metrics(pipeline, X_val, y_val)
    print(f"  accuracy:  {val_m['accuracy']:.3f}")
    print(f"  macro-F1:  {val_m['macro_f1']:.3f}")
    print(f"  latency:   {val_m['avg_latency_ms']:.4f} ms/query")

    print("\n--- Test metrics ---")
    test_m = eval_metrics(pipeline, X_test, y_test)
    print(f"  accuracy:  {test_m['accuracy']:.3f}")
    print(f"  macro-F1:  {test_m['macro_f1']:.3f}")
    print(f"  latency:   {test_m['avg_latency_ms']:.4f} ms/query")
    for cls in CLASSES:
        pc = test_m["per_class"][cls]
        print(f"    {cls:8s}: P={pc['precision']:.3f} R={pc['recall']:.3f} F1={pc['f1']:.3f} n={pc['support']}")
    print(f"  confusion matrix (rows=actual LOW/MED/HIGH):")
    for row in test_m["confusion_matrix"]:
        print(f"    {row}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, ARTIFACT)
    print(f"\nModel saved → {ARTIFACT}")

    metrics = {
        "note": (
            "All metrics are computed on held-out data never seen during training "
            "or hyperparameter selection. Probabilities from predict_proba are "
            "decision scores (softmax outputs), NOT calibrated confidence values."
        ),
        "split": {
            "train": len(X_train),
            "val":   len(X_val),
            "test":  len(X_test),
            "train_class_counts": dict(Counter(y_train)),
            "val_class_counts":   dict(Counter(y_val)),
            "test_class_counts":  dict(Counter(y_test)),
        },
        "validation": val_m,
        "test": test_m,
    }
    with open(METRICS_OUT, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    print(f"Metrics saved → {METRICS_OUT}")


if __name__ == "__main__":
    main()
