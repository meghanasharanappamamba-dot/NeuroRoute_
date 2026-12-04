"""
HybridComplexityClassifier – NeuroRoute Phase 7C.

Wraps both the heuristic rule-based analyzer and the trained ML pipeline in
a single, mode-switchable classifier that is the sole entry point for
complexity classification across the entire backend.

Modes
-----
heuristic
    Pure rule-based scoring.  Zero startup cost, fully deterministic.
    Used as the automatic fallback when the ML artifact is unavailable.

ml
    Pure ML (TF-IDF + Logistic Regression) prediction.  Falls back to
    heuristic automatically if the artifact is missing or the prediction
    fails, with a logged warning.

hybrid  (default)
    Combines both classifiers using the policy described below.  Selected
    by default because it provides the best observed macro-F1 on the
    independent evaluation dataset while guaranteeing HIGH recall via
    the never-downgrade rule.

Hybrid decision policy (threshold = 0.50, chosen on validation data only)
--------------------------------------------------------------------------
1. Run the heuristic classifier (always fast, never fails).
2. Run the ML classifier.
3. If ML max probability < threshold → accept heuristic prediction.
4. If ML max probability ≥ threshold → accept the ML prediction, but
   never downgrade: if heuristic says HIGH and ML says MEDIUM, keep HIGH.
5. If the ML prediction fails for any reason → fall back to heuristic,
   set classification_source = "heuristic_fallback".

Probability disclaimer
----------------------
ml_probability and ml_probabilities are softmax decision scores from
LogisticRegression — they are NOT calibrated confidence values.  A score
of 0.70 does not guarantee a 70% correct prediction rate.  The field
names reflect this: "ml_probability" (not "confidence").
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from backend.schemas import Complexity

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_ARTIFACT = ROOT / "models" / "complexity_classifier.joblib"

# Complexity ordering for the never-downgrade rule.
_COMPLEXITY_ORDER: dict[str, int] = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}
_CLASSES = ("LOW", "MEDIUM", "HIGH")
_VALID_MODES = ("heuristic", "ml", "hybrid")

# Threshold selected on validation data (Phase 7C, threshold-selection script).
# Never tune this against the test set or independent evaluation dataset.
DEFAULT_ML_THRESHOLD: float = 0.50


@dataclass
class ClassificationResult:
    """
    Full classification output from the HybridComplexityClassifier.

    Fields
    ------
    complexity          Final complexity decision (LOW / MEDIUM / HIGH).
    classifier_mode     Mode that produced this result: "heuristic", "ml",
                        or "hybrid".
    classification_source
                        Which classifier actually determined the final answer:
                        "heuristic", "ml", "hybrid_heuristic_wins",
                        "hybrid_ml_wins", "hybrid_agree", or
                        "heuristic_fallback".
    heuristic_complexity
                        The raw heuristic prediction (always present).
    ml_complexity       The raw ML prediction, or None when ML is unavailable.
    ml_probability      Highest class probability from the ML model (decision
                        score, NOT calibrated confidence), or None.
    ml_probabilities    Per-class probabilities {"LOW": p, "MEDIUM": p,
                        "HIGH": p}, or None.
    classification_latency_ms
                        Wall-clock time for the classification step only
                        (ms, measured with time.perf_counter()).
    classification_reason
                        Human-readable explanation of the decision.
    ml_available        Whether the ML artifact is loaded and functional.
    """
    complexity:                   Complexity
    classifier_mode:              str
    classification_source:        str
    heuristic_complexity:         str
    ml_complexity:                Optional[str]
    ml_probability:               Optional[float]
    ml_probabilities:             Optional[dict[str, float]]
    classification_latency_ms:    float
    classification_reason:        str
    ml_available:                 bool


class HybridComplexityClassifier:
    """
    Mode-switchable complexity classifier.

    Usage::

        clf = HybridComplexityClassifier(mode="hybrid")
        result = clf.classify("Prove the spectral theorem.")
        result.complexity          # Complexity.HIGH
        result.ml_probability      # 0.72  (decision score, not confidence)
        result.classification_source  # "hybrid_ml_wins"

    Parameters
    ----------
    mode:
        "heuristic" | "ml" | "hybrid" (default).
    ml_threshold:
        ML confidence threshold for accepting the ML prediction.
        Default 0.50, selected on validation data.
    artifact_path:
        Path to the joblib artifact.  Defaults to
        ``<project_root>/models/complexity_classifier.joblib``.
    """

    def __init__(
        self,
        mode: str = "hybrid",
        ml_threshold: float = DEFAULT_ML_THRESHOLD,
        artifact_path: Optional[Path] = None,
    ) -> None:
        if mode not in _VALID_MODES:
            raise ValueError(f"mode must be one of {_VALID_MODES}, got {mode!r}")

        self._mode       = mode
        self._threshold  = ml_threshold
        self._artifact   = Path(artifact_path) if artifact_path else DEFAULT_ARTIFACT
        self._ml_clf     = None   # loaded lazily at first classify() call
        self._ml_loaded  = False
        self._ml_error   = ""

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def ml_available(self) -> bool:
        return self._ml_loaded

    # ------------------------------------------------------------------
    # Startup loading
    # ------------------------------------------------------------------

    def load_ml(self) -> "HybridComplexityClassifier":
        """
        Eagerly load the ML artifact.

        Safe to call even if mode == "heuristic" (becomes a no-op).
        Returns self for chaining.
        """
        if self._mode == "heuristic":
            return self
        try:
            from backend.ml.classifier import ComplexityClassifier
            clf = ComplexityClassifier(model_path=self._artifact).load()
            self._ml_clf    = clf
            self._ml_loaded = True
            logger.info("ML classifier loaded from %s", self._artifact)
        except Exception as exc:
            self._ml_error  = str(exc)
            self._ml_loaded = False
            logger.warning(
                "ML artifact unavailable (%s: %s) — falling back to heuristic",
                type(exc).__name__, exc,
            )
        return self

    # ------------------------------------------------------------------
    # Classification
    # ------------------------------------------------------------------

    def classify(self, query: str) -> ClassificationResult:
        """
        Classify *query* according to the configured mode.

        Raises
        ------
        ValueError
            If *query* is empty / whitespace-only.
        """
        if not query or not query.strip():
            raise ValueError("Query must be a non-empty string")

        # Lazy-load on first call if not already loaded.
        if not self._ml_loaded and self._mode in ("ml", "hybrid"):
            self.load_ml()

        t0 = time.perf_counter()
        result = self._dispatch(query)
        result.classification_latency_ms = round((time.perf_counter() - t0) * 1000, 3)
        return result

    def _dispatch(self, query: str) -> ClassificationResult:
        if self._mode == "heuristic":
            return self._run_heuristic_only(query)
        elif self._mode == "ml":
            return self._run_ml_only(query)
        else:
            return self._run_hybrid(query)

    # ------------------------------------------------------------------
    # Mode implementations
    # ------------------------------------------------------------------

    @staticmethod
    def _heuristic_complexity(query: str) -> str:
        from backend.router.analyzer import QueryAnalyzer
        return QueryAnalyzer().analyze(query).complexity.value

    def _ml_predict(self, query: str) -> Optional[dict]:
        """Return ML prediction dict or None on failure."""
        if not self._ml_loaded or self._ml_clf is None:
            return None
        try:
            return self._ml_clf.predict(query)
        except Exception as exc:
            logger.warning("ML prediction failed (%s) — using heuristic", exc)
            return None

    def _run_heuristic_only(self, query: str) -> ClassificationResult:
        h = self._heuristic_complexity(query)
        return ClassificationResult(
            complexity                = Complexity(h),
            classifier_mode           = "heuristic",
            classification_source     = "heuristic",
            heuristic_complexity      = h,
            ml_complexity             = None,
            ml_probability            = None,
            ml_probabilities          = None,
            classification_latency_ms = 0.0,   # filled by caller
            classification_reason     = f"Heuristic rule-based classifier: {h}.",
            ml_available              = False,
        )

    def _run_ml_only(self, query: str) -> ClassificationResult:
        h    = self._heuristic_complexity(query)   # always compute for transparency
        pred = self._ml_predict(query)

        if pred is None:
            # ML unavailable → fallback to heuristic
            return ClassificationResult(
                complexity                = Complexity(h),
                classifier_mode           = "ml",
                classification_source     = "heuristic_fallback",
                heuristic_complexity      = h,
                ml_complexity             = None,
                ml_probability            = None,
                ml_probabilities          = None,
                classification_latency_ms = 0.0,
                classification_reason     = (
                    "ML mode requested but artifact unavailable — "
                    f"fell back to heuristic: {h}."
                ),
                ml_available              = False,
            )

        ml = pred["predicted_complexity"]
        return ClassificationResult(
            complexity                = Complexity(ml),
            classifier_mode           = "ml",
            classification_source     = "ml",
            heuristic_complexity      = h,
            ml_complexity             = ml,
            ml_probability            = pred["max_probability"],
            ml_probabilities          = pred["probabilities"],
            classification_latency_ms = 0.0,
            classification_reason     = (
                f"ML classifier (uncalibrated score {pred['max_probability']:.2f}): {ml}. "
                f"Heuristic (for reference): {h}."
            ),
            ml_available              = True,
        )

    def _run_hybrid(self, query: str) -> ClassificationResult:
        h    = self._heuristic_complexity(query)
        pred = self._ml_predict(query)

        if pred is None:
            return ClassificationResult(
                complexity                = Complexity(h),
                classifier_mode           = "hybrid",
                classification_source     = "heuristic_fallback",
                heuristic_complexity      = h,
                ml_complexity             = None,
                ml_probability            = None,
                ml_probabilities          = None,
                classification_latency_ms = 0.0,
                classification_reason     = (
                    "Hybrid mode: ML unavailable — fell back to heuristic: "
                    f"{h}."
                ),
                ml_available              = False,
            )

        ml      = pred["predicted_complexity"]
        max_p   = pred["max_probability"]
        ml_avail = True

        if max_p < self._threshold:
            # ML not confident enough → trust heuristic
            final  = h
            source = "heuristic"
            reason = (
                f"Hybrid: ML score {max_p:.2f} < threshold {self._threshold:.2f} "
                f"→ heuristic wins: {h}."
            )
        elif h == ml:
            # Both agree
            final  = h
            source = "hybrid_agree"
            reason = (
                f"Hybrid: ML ({ml}, score {max_p:.2f}) and heuristic agree: {h}."
            )
        elif _COMPLEXITY_ORDER[ml] > _COMPLEXITY_ORDER[h]:
            # ML predicts higher complexity — accept (never downgrade applies
            # the other way: we also don't downgrade when heuristic is higher)
            final  = ml
            source = "hybrid_ml_wins"
            reason = (
                f"Hybrid: ML ({ml}, score {max_p:.2f}) predicts higher complexity "
                f"than heuristic ({h}) → ML wins: {ml}."
            )
        else:
            # Heuristic is higher — never downgrade
            final  = h
            source = "hybrid_heuristic_wins"
            reason = (
                f"Hybrid: ML ({ml}, score {max_p:.2f}) predicts lower complexity "
                f"than heuristic ({h}) → heuristic wins (never-downgrade rule): {h}."
            )

        return ClassificationResult(
            complexity                = Complexity(final),
            classifier_mode           = "hybrid",
            classification_source     = source,
            heuristic_complexity      = h,
            ml_complexity             = ml,
            ml_probability            = max_p,
            ml_probabilities          = pred["probabilities"],
            classification_latency_ms = 0.0,
            classification_reason     = reason,
            ml_available              = ml_avail,
        )

    # ------------------------------------------------------------------
    # Health
    # ------------------------------------------------------------------

    def health_check(self) -> bool:
        """True if the classifier can operate (always true for heuristic mode)."""
        if self._mode == "heuristic":
            return True
        return self._ml_loaded
