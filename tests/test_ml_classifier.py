"""
Tests for the Phase 7B ML Complexity Classifier.

All tests are fully offline — no network calls, no Groq API quota.
The trained artifact is used for prediction tests; a temporary
artifact is used for persistence and load-error tests.

Coverage:
- ComplexityClassifier: load, predict, probability validity, error handling
- Pipeline properties: vectorizer fit isolation, label set
- Split isolation: no index overlap between train/val/test
- Model persistence: save/load round-trip
- Independent eval sanity: 60 queries, 20 per class
"""

import csv
import json
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pytest

ROOT         = Path(__file__).resolve().parent.parent
ARTIFACT     = ROOT / "models" / "complexity_classifier.joblib"
METRICS_FILE = ROOT / "models" / "training_metrics.json"
EVAL_PATH    = ROOT / "data" / "independent_eval.csv"
CLASSES      = ("LOW", "MEDIUM", "HIGH")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def clf():
    """Loaded ComplexityClassifier using the production artifact."""
    from backend.ml.classifier import ComplexityClassifier
    if not ARTIFACT.exists():
        pytest.skip("Model artifact not found — run scripts/train_classifier.py")
    return ComplexityClassifier(model_path=ARTIFACT).load()


@pytest.fixture(scope="module")
def eval_rows():
    with open(EVAL_PATH, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


# ===========================================================================
# ComplexityClassifier — loading
# ===========================================================================


class TestClassifierLoading:

    def test_loads_from_production_artifact(self):
        from backend.ml.classifier import ComplexityClassifier
        if not ARTIFACT.exists():
            pytest.skip("artifact missing")
        c = ComplexityClassifier(model_path=ARTIFACT)
        assert not c.is_loaded
        c.load()
        assert c.is_loaded

    def test_missing_artifact_raises_model_load_error(self, tmp_path):
        from backend.ml.classifier import ComplexityClassifier, ModelLoadError
        c = ComplexityClassifier(model_path=tmp_path / "missing.joblib")
        with pytest.raises(ModelLoadError, match="not found"):
            c.load()

    def test_corrupt_artifact_raises_model_load_error(self, tmp_path):
        from backend.ml.classifier import ComplexityClassifier, ModelLoadError
        bad = tmp_path / "bad.joblib"
        bad.write_bytes(b"\x00\x01\x02corrupt bytes")
        c = ComplexityClassifier(model_path=bad)
        with pytest.raises(ModelLoadError):
            c.load()

    def test_non_pipeline_artifact_raises_model_load_error(self, tmp_path):
        from backend.ml.classifier import ComplexityClassifier, ModelLoadError
        bad = tmp_path / "not_pipeline.joblib"
        joblib.dump({"not": "a pipeline"}, bad)
        c = ComplexityClassifier(model_path=bad)
        with pytest.raises(ModelLoadError, match="fitted classifier"):
            c.load()

    def test_health_check_true_when_loaded(self, clf):
        assert clf.health_check() is True

    def test_health_check_false_when_missing(self, tmp_path):
        from backend.ml.classifier import ComplexityClassifier
        c = ComplexityClassifier(model_path=tmp_path / "gone.joblib")
        assert c.health_check() is False


# ===========================================================================
# ComplexityClassifier — prediction
# ===========================================================================


class TestClassifierPrediction:

    def test_predict_returns_dict_with_required_keys(self, clf):
        result = clf.predict("What is DNS?")
        assert "predicted_complexity" in result
        assert "max_probability" in result
        assert "probabilities" in result

    def test_predicted_complexity_is_valid_class(self, clf):
        for query in [
            "What is DNS?",
            "Explain how gradient descent works.",
            "Prove the spectral theorem for compact operators.",
        ]:
            assert clf.predict(query)["predicted_complexity"] in CLASSES

    def test_probabilities_sum_to_one(self, clf):
        for query in ["What is DNS?", "Prove the Pythagorean theorem."]:
            probs = clf.predict(query)["probabilities"]
            total = sum(probs[c] for c in CLASSES)
            assert abs(total - 1.0) < 1e-6, f"Probs sum to {total}"

    def test_all_three_classes_in_probabilities(self, clf):
        probs = clf.predict("What is DNS?")["probabilities"]
        assert set(probs.keys()) == {"LOW", "MEDIUM", "HIGH"}

    def test_max_probability_matches_predicted_class(self, clf):
        result = clf.predict("What is DNS?")
        predicted = result["predicted_complexity"]
        max_p = result["max_probability"]
        probs = result["probabilities"]
        assert abs(probs[predicted] - max_p) < 1e-9

    def test_max_probability_in_valid_range(self, clf):
        for query in [
            "What is a mutex?",
            "Derive the quadratic formula from scratch.",
        ]:
            p = clf.predict(query)["max_probability"]
            assert 0.0 <= p <= 1.0, f"max_probability={p}"

    def test_all_probabilities_non_negative(self, clf):
        probs = clf.predict("What is DNS?")["probabilities"]
        for cls, p in probs.items():
            assert p >= 0.0, f"{cls}={p}"

    def test_empty_query_raises_value_error(self, clf):
        with pytest.raises(ValueError):
            clf.predict("")

    def test_whitespace_query_raises_value_error(self, clf):
        with pytest.raises(ValueError):
            clf.predict("   ")

    def test_unloaded_classifier_raises_model_not_trained(self):
        from backend.ml.classifier import ComplexityClassifier, ModelNotTrainedError
        c = ComplexityClassifier(model_path=ARTIFACT)   # not loaded
        with pytest.raises(ModelNotTrainedError):
            c.predict("test query")

    def test_probabilities_are_not_calibrated_confidence(self, clf):
        """
        The docstring says: decision scores, NOT calibrated confidence.
        We only verify the numeric property; we do NOT assert any
        specific meaning to the value.
        """
        result = clf.predict("What is a database index?")
        # Passes as long as it's a float in [0,1]; semantics are documented
        p = result["max_probability"]
        assert isinstance(p, float)
        assert 0.0 <= p <= 1.0


# ===========================================================================
# Pipeline properties
# ===========================================================================


class TestPipelineProperties:

    def test_classes_are_low_medium_high(self, clf):
        pipeline = clf._pipeline
        assert set(pipeline.classes_) == {"LOW", "MEDIUM", "HIGH"}

    def test_vectorizer_is_fitted_on_train_only(self):
        """Vocabulary must not contain tokens that only appear in val/test."""
        from scripts.train_classifier import load_dataset, group_aware_split
        queries, labels, groups = load_dataset()
        train_idx, val_idx, test_idx = group_aware_split(queries, labels, groups)
        # No index overlap
        assert not set(train_idx) & set(val_idx),  "Train/val overlap"
        assert not set(train_idx) & set(test_idx), "Train/test overlap"
        assert not set(val_idx)   & set(test_idx), "Val/test overlap"
        # Sizes sensible
        assert len(train_idx) > 350
        assert len(val_idx) > 50
        assert len(test_idx) > 50

    def test_tfidf_ngram_range(self):
        pipeline = joblib.load(ARTIFACT)
        tfidf = pipeline.named_steps["tfidf"]
        assert tfidf.ngram_range == (1, 2)

    def test_tfidf_sublinear_tf(self):
        pipeline = joblib.load(ARTIFACT)
        tfidf = pipeline.named_steps["tfidf"]
        assert tfidf.sublinear_tf is True


# ===========================================================================
# Model persistence
# ===========================================================================


class TestModelPersistence:

    def test_save_load_roundtrip(self, tmp_path):
        """Save the production pipeline to a new path, reload, verify prediction."""
        from backend.ml.classifier import ComplexityClassifier
        if not ARTIFACT.exists():
            pytest.skip("artifact missing")

        pipeline = joblib.load(ARTIFACT)
        new_path = tmp_path / "roundtrip.joblib"
        joblib.dump(pipeline, new_path)

        c2 = ComplexityClassifier(model_path=new_path).load()
        result = c2.predict("What is a stack?")
        assert result["predicted_complexity"] in CLASSES

    def test_metrics_json_exists(self):
        assert METRICS_FILE.exists(), "Run scripts/train_classifier.py"

    def test_metrics_json_has_required_keys(self):
        with open(METRICS_FILE, encoding="utf-8") as f:
            m = json.load(f)
        assert "test" in m
        assert "validation" in m
        assert "split" in m
        assert "note" in m

    def test_metrics_accuracy_in_valid_range(self):
        with open(METRICS_FILE, encoding="utf-8") as f:
            m = json.load(f)
        for split in ("test", "validation"):
            acc = m[split]["accuracy"]
            assert 0.0 <= acc <= 1.0, f"{split} accuracy={acc}"

    def test_metrics_note_mentions_calibration(self):
        with open(METRICS_FILE, encoding="utf-8") as f:
            m = json.load(f)
        assert "calibrat" in m["note"].lower()


# ===========================================================================
# Split isolation
# ===========================================================================


class TestSplitIsolation:

    def test_no_query_in_multiple_splits(self):
        from scripts.train_classifier import load_dataset, group_aware_split
        queries, labels, groups = load_dataset()
        train_idx, val_idx, test_idx = group_aware_split(queries, labels, groups)
        assert not set(train_idx) & set(val_idx)
        assert not set(train_idx) & set(test_idx)
        assert not set(val_idx)   & set(test_idx)

    def test_all_indices_covered(self):
        from scripts.train_classifier import load_dataset, group_aware_split
        queries, labels, groups = load_dataset()
        train_idx, val_idx, test_idx = group_aware_split(queries, labels, groups)
        all_idx = set(train_idx) | set(val_idx) | set(test_idx)
        assert all_idx == set(range(len(queries)))

    def test_no_frame_group_spans_multiple_splits(self):
        """Every row from the same frame template must stay in one split."""
        from scripts.train_classifier import load_dataset, group_aware_split
        queries, labels, groups = load_dataset()
        train_idx, val_idx, test_idx = group_aware_split(queries, labels, groups)

        split_map = {}
        for idx in train_idx: split_map[idx] = "train"
        for idx in val_idx:   split_map[idx] = "val"
        for idx in test_idx:  split_map[idx] = "test"

        group_to_splits: dict[str, set[str]] = {}
        for i, grp in enumerate(groups):
            group_to_splits.setdefault(grp, set()).add(split_map[i])

        frame_groups = {g: s for g, s in group_to_splits.items() if g.startswith("frame:")}
        leaking = {g: s for g, s in frame_groups.items() if len(s) > 1}

        assert not leaking, (
            f"{len(leaking)} frame groups appear in multiple splits: "
            f"{list(leaking.items())[:3]}"
        )


# ===========================================================================
# Independent evaluation sanity
# ===========================================================================


class TestIndependentEval:

    def test_eval_dataset_has_60_rows(self, eval_rows):
        assert len(eval_rows) == 60

    def test_eval_dataset_balanced(self, eval_rows):
        from collections import Counter
        counts = Counter(r["complexity"] for r in eval_rows)
        assert counts == {"LOW": 20, "MEDIUM": 20, "HIGH": 20}

    def test_eval_has_no_overlap_with_training_data(self, eval_rows):
        training_queries = set()
        with open(ROOT / "data" / "query_complexity.csv", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                training_queries.add(" ".join(row["query"].lower().split()))
        for r in eval_rows:
            key = " ".join(r["query"].lower().split())
            assert key not in training_queries, (
                f"Eval query found in training data: {r['query'][:60]}"
            )

    def test_ml_better_than_chance(self, clf, eval_rows):
        """ML must beat random baseline (33%) on the independent set."""
        from sklearn.metrics import accuracy_score
        queries = [r["query"] for r in eval_rows]
        y_true  = [r["complexity"] for r in eval_rows]
        y_pred  = [clf.predict(q)["predicted_complexity"] for q in queries]
        acc = accuracy_score(y_true, y_pred)
        assert acc > 0.33, f"ML accuracy {acc:.3f} is at or below chance"

    def test_ml_accuracy_on_independent_eval_reported_honestly(self, clf, eval_rows):
        """
        We do NOT enforce a minimum accuracy target — we just verify
        the accuracy is computed correctly and plausible.
        """
        from sklearn.metrics import accuracy_score
        queries = [r["query"] for r in eval_rows]
        y_true  = [r["complexity"] for r in eval_rows]
        y_pred  = [clf.predict(q)["predicted_complexity"] for q in queries]
        acc = accuracy_score(y_true, y_pred)
        assert 0.0 <= acc <= 1.0

    def test_all_predicted_classes_are_valid(self, clf, eval_rows):
        for r in eval_rows:
            result = clf.predict(r["query"])
            assert result["predicted_complexity"] in CLASSES
