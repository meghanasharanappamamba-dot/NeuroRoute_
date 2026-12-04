"""
ComplexityClassifier – NeuroRoute Phase 7B.

A thin, reusable wrapper around the trained scikit-learn pipeline
(TfidfVectorizer with unigrams+bigrams → LogisticRegression) stored as a
joblib artifact in ``models/complexity_classifier.joblib``.

Important distinction
---------------------
The ``max_probability`` returned by ``predict`` is the *model's internal
decision score* — the highest class probability from softmax-normalized
logistic regression.  It is NOT a calibrated confidence.  Without isotonic
or Platt calibration on held-out data, a 0.7 probability does not mean the
prediction is correct 70% of the time.  Consumers must treat it as a
relative certainty signal, not a guaranteed correctness rate.

Security note
-------------
Only local, trusted artifacts are loaded.  The artifact path is fixed to
the project's ``models/`` directory by default; loading arbitrary
user-supplied pickle files is not supported (joblib/pickle deserialization
of untrusted data is unsafe).
"""

import os
from pathlib import Path
from typing import Optional

import joblib

# Valid label set, mirrors backend.schemas.Complexity values.
_VALID_COMPLEXITIES = ("LOW", "MEDIUM", "HIGH")

# Default artifact location (project_root/models/...).
_DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent.parent.parent / "models" / "complexity_classifier.joblib"
)


class ModelNotTrainedError(Exception):
    """Raised when the classifier is used before a model was loaded."""


class ModelLoadError(Exception):
    """Raised when the model artifact is missing, unreadable or invalid."""


class ComplexityClassifier:
    """
    Loads the trained pipeline and predicts query complexity.

    Usage::

        clf = ComplexityClassifier()                 # default artifact
        result = clf.predict("What is DNS?")

        result.predicted_complexity   # "LOW"
        result.max_probability        # 0.71  (decision score, NOT calibrated)
        result.probabilities          # {"LOW": 0.71, "MEDIUM": 0.2, "HIGH": 0.09}
    """

    def __init__(self, model_path: Optional[Path] = None) -> None:
        """
        Parameters
        ----------
        model_path:
            Path to the joblib artifact.  Defaults to
            ``<project_root>/models/complexity_classifier.joblib``.
        """
        self._model_path = Path(model_path) if model_path else _DEFAULT_MODEL_PATH
        self._pipeline = None  # loaded lazily or explicitly

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    @property
    def is_loaded(self) -> bool:
        return self._pipeline is not None

    @property
    def model_path(self) -> Path:
        return self._model_path

    def load(self) -> "ComplexityClassifier":
        """
        Load the pipeline artifact from disk.

        Raises
        ------
        ModelLoadError
            If the file is missing, unreadable, or does not contain a
            fitted scikit-learn pipeline with the expected structure.
        """
        if not self._model_path.exists():
            raise ModelLoadError(
                f"Model artifact not found at {self._model_path}. "
                "Run scripts/train_classifier.py to produce it."
            )
        try:
            artifact = joblib.load(self._model_path)
        except Exception as exc:
            raise ModelLoadError(
                f"Could not load model artifact {self._model_path}: "
                f"{type(exc).__name__}"
            ) from exc

        # Structural sanity check: must expose predict and predict_proba.
        if not hasattr(artifact, "predict") or not hasattr(artifact, "predict_proba"):
            raise ModelLoadError(
                "Loaded artifact is not a fitted classifier pipeline "
                "(missing predict / predict_proba)."
            )
        self._pipeline = artifact
        return self

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(self, query: str) -> dict:
        """
        Predict the complexity tier for *query*.

        Parameters
        ----------
        query:
            A non-empty query string.

        Returns
        -------
        dict with keys:
            ``predicted_complexity`` — "LOW" | "MEDIUM" | "HIGH"
            ``max_probability``     — highest class probability (decision
                                      score, not calibrated confidence)
            ``probabilities``       — {"LOW": p, "MEDIUM": p, "HIGH": p}

        Raises
        ------
        ValueError
            If *query* is empty / whitespace-only.
        ModelNotTrainedError
            If no model has been loaded.
        """
        if not query or not query.strip():
            raise ValueError("Query must be a non-empty string")
        if self._pipeline is None:
            raise ModelNotTrainedError(
                "No model loaded — call load() first or check that "
                "training produced the artifact."
            )

        proba = self._pipeline.predict_proba([query])[0]
        classes = [str(c) for c in self._pipeline.classes_]

        probabilities = {c: float(p) for c, p in zip(classes, proba)}
        best = max(probabilities, key=probabilities.get)

        return {
            "predicted_complexity": best,
            "max_probability": probabilities[best],
            "probabilities": {
                # Always expose all three tiers, 0.0 where absent
                tier: probabilities.get(tier, 0.0)
                for tier in _VALID_COMPLEXITIES
            },
        }

    # ------------------------------------------------------------------
    # Health
    # ------------------------------------------------------------------

    def health_check(self) -> bool:
        """True when a model is loaded; never calls the network."""
        try:
            if self._pipeline is None and self._model_path.exists():
                self.load()
            return self._pipeline is not None
        except Exception:
            return False
