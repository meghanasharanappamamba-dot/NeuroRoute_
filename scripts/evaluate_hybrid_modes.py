"""
Hybrid Mode Classifier Evaluation – NeuroRoute Phase 11 / Part B.

Evaluates THREE classification modes on the SAME datasets:
  - heuristic : rule-based QueryAnalyzer complexity
  - ml        : ML-only (TF-IDF + LogisticRegression artifact)
  - hybrid    : HybridComplexityClassifier (threshold 0.50, never-downgrade)

Datasets (no retraining, no tuning — evaluation only):
  1. Held-out test split from data/query_complexity.csv
     (deterministic StratifiedGroupKFold split, seed 42 — identical to
      the split used at training time, so the ML model never saw these rows).
  2. data/independent_eval.csv (60 queries, never used in training/tuning).

Also verifies template-group isolation across the split and reports
any leakage found.

Outputs a JSON file with all metrics and prints a readable comparison.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ROOT = Path(__file__).resolve().parent.parent
ARTIFACT = ROOT / "models" / "complexity_classifier.joblib"
OUT = ROOT / "benchmarks" / "classifier_eval_results.json"

ORDER = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}
CLASSES = ["LOW", "MEDIUM", "HIGH"]


def _metrics(y_true, y_pred):
    """Accuracy, macro-F1, per-class P/R/F1, confusion, HIGH recall,
    under/over-routing rates."""
    n = len(y_true)
    correct = sum(t == p for t, p in zip(y_true, y_pred))
    accuracy = correct / n if n else None

    per_class = {}
    f1s = []
    for cls in CLASSES:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p != cls)
        prec = tp / (tp + fp) if (tp + fp) else None
        rec = tp / (tp + fn) if (tp + fn) else None
        f1 = (2 * prec * rec / (prec + rec)) if (prec and rec) else (0.0 if (prec is not None or rec is not None) else None)
        if f1 is not None:
            f1s.append(f1)
        per_class[cls] = {"precision": prec, "recall": rec, "f1": f1,
                          "support": sum(1 for t in y_true if t == cls)}
    macro_f1 = sum(f1s) / len(f1s) if f1s else None

    # Confusion matrix rows=true, cols=pred
    cm = [[0, 0, 0] for _ in CLASSES]
    for t, p in zip(y_true, y_pred):
        cm[ORDER[t]][ORDER[p]] += 1

    high_recall = per_class["HIGH"]["recall"]

    n_high = sum(1 for t in y_true if t == "HIGH")
    under = sum(1 for t, p in zip(y_true, y_pred)
                if t == "HIGH" and ORDER[p] < ORDER[t])
    n_low = sum(1 for t in y_true if t == "LOW")
    over = sum(1 for t, p in zip(y_true, y_pred)
               if t == "LOW" and ORDER[p] > ORDER[t])

    return {
        "n": n,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "high_recall": high_recall,
        "per_class": per_class,
        "confusion_matrix": cm,
        "under_routing_rate": (under / n_high) if n_high else None,
        "over_routing_rate": (over / n_low) if n_low else None,
        "under_routing_count": under,
        "over_routing_count": over,
    }


def _load_heldout():
    """Return (test_queries, test_labels, leakage_report)."""
    from scripts.train_classifier import load_dataset, group_aware_split
    from scripts.generate_dataset import query_group_map

    queries, labels, groups = load_dataset()
    train_idx, val_idx, test_idx = group_aware_split(queries, labels, groups)

    X_test = [queries[i] for i in test_idx]
    y_test = [labels[i] for i in test_idx]

    # Template-group isolation check: no frame group spans multiple splits.
    split_map = {}
    for i in train_idx: split_map[i] = "train"
    for i in val_idx:   split_map[i] = "val"
    for i in test_idx:  split_map[i] = "test"
    group_to_splits = {}
    gmap = query_group_map()
    for i, q in enumerate(queries):
        g = gmap.get(" ".join(q.lower().split()), f"unk:{i}")
        group_to_splits.setdefault(g, set()).add(split_map[i])
    leaking = {g: sorted(s) for g, s in group_to_splits.items()
               if g.startswith("frame:") and len(s) > 1}

    return X_test, y_test, {
        "frame_groups_total": sum(1 for g in group_to_splits if g.startswith("frame:")),
        "leaking_frame_groups": len(leaking),
        "leakage_examples": dict(list(leaking.items())[:3]),
    }


def _load_independent():
    with open(ROOT / "data" / "independent_eval.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [r["query"] for r in rows], [r["complexity"] for r in rows]


def _predict_heuristic(queries):
    from backend.router.analyzer import QueryAnalyzer
    a = QueryAnalyzer()
    return [a.analyze(q).complexity.value for q in queries]


def _predict_ml(queries):
    from backend.ml.classifier import ComplexityClassifier
    clf = ComplexityClassifier(model_path=ARTIFACT).load()
    return [clf.predict(q)["predicted_complexity"] for q in queries]


def _predict_hybrid(queries):
    from backend.ml.hybrid import HybridComplexityClassifier
    clf = HybridComplexityClassifier(mode="hybrid", ml_threshold=0.50).load_ml()
    return [clf.classify(q).complexity.value for q in queries]


def main():
    print("=" * 66)
    print("  Phase 11 / Part B — Classifier Mode Evaluation")
    print("=" * 66)

    if not ARTIFACT.exists():
        sys.exit("ML artifact missing — run scripts/train_classifier.py first.")

    X_test, y_test, leakage = _load_heldout()
    X_ind, y_ind = _load_independent()

    print(f"\nHeld-out test set: {len(X_test)} queries "
          f"({dict(Counter(y_test))})")
    print(f"Independent eval:  {len(X_ind)} queries "
          f"({dict(Counter(y_ind))})")

    print("\nTemplate-group isolation (held-out split):")
    print(f"  frame groups: {leakage['frame_groups_total']}, "
          f"leaking: {leakage['leaking_frame_groups']}")
    if leakage["leaking_frame_groups"]:
        print(f"  LEAKAGE DETECTED: {leakage['leakage_examples']}")

    results = {"leakage_check": leakage, "datasets": {}}

    for name, (X, y) in {
        "held_out_test": (X_test, y_test),
        "independent_eval": (X_ind, y_ind),
    }.items():
        print(f"\n{'-'*66}\n  Dataset: {name}\n{'-'*66}")
        ds = {}
        for mode_name, predictor in [
            ("heuristic", _predict_heuristic),
            ("ml", _predict_ml),
            ("hybrid", _predict_hybrid),
        ]:
            preds = predictor(X)
            m = _metrics(y, preds)
            ds[mode_name] = m
            print(f"\n  {mode_name:9s}  acc={m['accuracy']:.3f}  "
                  f"macroF1={m['macro_f1']:.3f}  "
                  f"HIGHrec={m['high_recall'] if m['high_recall'] is not None else 'N/A'}")
            print(f"             under-route={m['under_routing_count']}/{sum(1 for t in y if t=='HIGH')}  "
                  f"over-route={m['over_routing_count']}/{sum(1 for t in y if t=='LOW')}")
            print(f"             confusion (rows LOW/MED/HIGH x cols): {m['confusion_matrix']}")
        results["datasets"][name] = ds

    # Summary comparison table
    print(f"\n{'='*66}\n  SUMMARY (accuracy / macro-F1 / HIGH recall)\n{'='*66}")
    for ds_name, ds in results["datasets"].items():
        for mode in ("heuristic", "ml", "hybrid"):
            m = ds[mode]
            hr = f"{m['high_recall']:.2f}" if m["high_recall"] is not None else "N/A"
            print(f"  {ds_name:18s} {mode:9s} "
                  f"{m['accuracy']:.3f} / {m['macro_f1']:.3f} / {hr}")
        print()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved → {OUT}")
    print("\nNote: hybrid never-downgrades the heuristic HIGH prediction, so")
    print("under-routing (HIGH→lower) cannot exceed the heuristic's rate.")


if __name__ == "__main__":
    main()
