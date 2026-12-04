"""
Heuristic Query Analyzer – NeuroRoute Phase 2 / 7C.

Classifies an incoming query into a task type (factual, explanation,
summarization, coding, mathematics, reasoning, general) and a complexity
tier (LOW / MEDIUM / HIGH).

Phase 2: pure rule-based scoring.
Phase 7C: accepts an optional HybridComplexityClassifier that overrides
the complexity tier while keeping task-type detection heuristic.  When
no classifier is supplied the analyzer behaves exactly as before.

Design contract
---------------
* Public interface: ``QueryAnalyzer.analyze(query: str) -> AnalyzeResponse``.
* Task-type detection always uses the heuristic rules (no ML model covers it).
* Complexity classification uses whatever classifier is injected; defaults
  to the pure heuristic path for backward compatibility.
* analysis_method reflects the actual method used ("heuristic",
  "hybrid", "ml", or "hybrid_fallback").
"""

import re
from typing import Optional

from backend.schemas import (
    AnalyzeResponse,
    Complexity,
    QueryFeatures,
    TaskType,
)

# ---------------------------------------------------------------------------
# Keyword lists
# ---------------------------------------------------------------------------

# Words that signal multi-step analytical or reasoning work.
# Note: "explain" is intentionally excluded here – it is handled by the
# dedicated explanation-phrase check at a higher priority in _detect_task_type.
_REASONING_KEYWORDS: frozenset[str] = frozenset({
    "why", "analyze", "analyse", "analysis", "compare", "contrast",
    "evaluate", "assess", "argue", "justify", "implications", "consequences",
    "therefore", "however", "although", "because", "since", "thus",
    "infer", "conclude", "deduce", "reasoning", "logic",
    # Formal reasoning / proof vocabulary
    "proof", "prove", "derive", "derivation", "theorem", "lemma",
    "corollary", "axiom", "induction", "formalize",
})

# Words / patterns that signal a programming-related request.
_CODING_KEYWORDS: frozenset[str] = frozenset({
    "code", "function", "class", "variable", "algorithm", "implement",
    "debug", "error", "exception", "loop", "array", "list", "dict",
    "string", "integer", "boolean", "api", "library", "framework",
    "python", "javascript", "java", "typescript", "rust", "golang",
    "sql", "html", "css", "bash", "script", "compile", "runtime",
    "refactor", "test", "unittest", "async", "thread", "recursion",
})

# Words that indicate a summarization task.
_SUMMARIZATION_KEYWORDS: frozenset[str] = frozenset({
    "summarize", "summarise", "summary", "tldr", "tl;dr",
    "brief", "overview", "outline", "condense", "recap",
})

# Words that indicate a factual look-up.
_FACTUAL_KEYWORDS: frozenset[str] = frozenset({
    "what", "who", "when", "where", "which", "define", "definition",
    "meaning", "capital", "population", "founded", "invented", "discovered",
})

# Words that indicate an explanation request.
_EXPLANATION_KEYWORDS: frozenset[str] = frozenset({
    "explain", "describe", "clarify", "elaborate", "illustrate",
    "how does", "how do", "walk me through", "tell me about",
})

# ---------------------------------------------------------------------------
# Complexity thresholds
# ---------------------------------------------------------------------------
# These constants are the single source of truth for the heuristic rules.
# Adjust them here if the classification feels off; the explanation text
# will reflect the new values automatically.

_LOW_WORD_MAX    = 10   # ≤ 10 words  → lean toward LOW
_HIGH_WORD_MIN   = 50   # ≥ 50 words  → lean toward HIGH

_LOW_REASON_MAX  = 0    # 0 reasoning keywords → no complexity boost
_HIGH_REASON_MIN = 3    # ≥ 3 reasoning keywords → push toward HIGH

_HIGH_MATH_MIN   = 2    # ≥ 2 math indicators → push toward HIGH


# ---------------------------------------------------------------------------
# Analyzer
# ---------------------------------------------------------------------------


class QueryAnalyzer:
    """
    Query analyzer with optional hybrid complexity classifier.

    Usage (Phase 2 / backward-compatible)::

        analyzer = QueryAnalyzer()
        result   = analyzer.analyze("Explain the difference between TCP and UDP")

    Usage (Phase 7C / with hybrid classifier)::

        from backend.ml.hybrid import HybridComplexityClassifier
        clf      = HybridComplexityClassifier(mode="hybrid").load_ml()
        analyzer = QueryAnalyzer(classifier=clf)
        result   = analyzer.analyze("Prove the spectral theorem.")
        # result.classifier_mode == "hybrid"
        # result.ml_probability  == 0.72  (uncalibrated decision score)
    """

    def __init__(self, classifier=None) -> None:
        """
        Parameters
        ----------
        classifier:
            Optional ``HybridComplexityClassifier``.  When provided its
            ``classify()`` output overrides the heuristic complexity tier
            and populates the Phase 7C fields in ``AnalyzeResponse``.
            When None the analyzer behaves identically to Phase 2.
        """
        self._classifier = classifier  # may be None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze(self, query: str) -> AnalyzeResponse:
        """
        Classify *query* and return a fully populated ``AnalyzeResponse``.

        Raises
        ------
        ValueError
            If *query* is empty or contains only whitespace.
        """
        if not query or not query.strip():
            raise ValueError("Query must not be empty or whitespace-only")

        features  = self._extract_features(query)
        task_type = self._detect_task_type(query, features)

        # --- Complexity: hybrid classifier or pure heuristic ---
        if self._classifier is not None:
            clf_result = self._classifier.classify(query)
            complexity = clf_result.complexity

            # Build a heuristic explanation using the winning complexity
            # (keeps the explanation field always populated).
            _, signals = self._classify_complexity(features, task_type)
            explanation = self._build_explanation(task_type, complexity, features, signals)

            # Determine analysis_method label
            source = clf_result.classification_source
            if source in ("heuristic", "heuristic_fallback"):
                analysis_method = "heuristic"
            elif source == "ml":
                analysis_method = "ml_classifier"
            else:
                analysis_method = clf_result.classifier_mode  # "hybrid"

            return AnalyzeResponse(
                task_type        = task_type,
                complexity       = complexity,
                features         = features,
                analysis_method  = analysis_method,
                explanation      = explanation,
                # Phase 7C fields
                classifier_mode           = clf_result.classifier_mode,
                classification_source     = clf_result.classification_source,
                heuristic_complexity      = clf_result.heuristic_complexity,
                ml_complexity             = clf_result.ml_complexity,
                ml_probability            = clf_result.ml_probability,
                ml_probabilities          = clf_result.ml_probabilities,
                classification_latency_ms = clf_result.classification_latency_ms,
                classification_reason     = clf_result.classification_reason,
                ml_available              = clf_result.ml_available,
            )
        else:
            # Pure heuristic path (Phase 2 behavior — unchanged)
            complexity, signals = self._classify_complexity(features, task_type)
            explanation = self._build_explanation(task_type, complexity, features, signals)
            return AnalyzeResponse(
                task_type       = task_type,
                complexity      = complexity,
                features        = features,
                analysis_method = "heuristic",
                explanation     = explanation,
            )

    @staticmethod
    def health_check() -> bool:
        """Return True; the heuristic analyzer has no external dependencies."""
        return True

    # ------------------------------------------------------------------
    # Feature extraction
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_features(query: str) -> QueryFeatures:
        tokens   = query.split()
        # Strip leading/trailing punctuation from each token before keyword
        # matching so "analyze," and "compare." still hit the keyword sets.
        words    = [re.sub(r"^\W+|\W+$", "", t.lower()) for t in tokens]
        word_set = set(words)

        # Sentence count: split on sentence-ending punctuation.
        sentences = [s.strip() for s in re.split(r"[.!?]+", query) if s.strip()]

        # Reasoning keywords: count distinct hits (not total occurrences).
        reasoning_hits = len(word_set & _REASONING_KEYWORDS)

        # Coding keywords: count distinct hits.
        coding_hits = len(word_set & _CODING_KEYWORDS)

        # Math indicators: digits, operators, common symbols, LaTeX-style tokens,
        # and math-domain vocabulary (including adjective/adverb forms such as
        # "mathematical" so that "with mathematical reasoning" is counted).
        math_pattern = re.compile(
            r"(\d+[\+\-\*/\^]\d+"      # e.g. 3+4, 10*2
            r"|\b\d+\.\d+\b"           # decimal numbers
            r"|[∑∫√π≤≥≠∞]"             # Unicode math symbols
            r"|\\[a-zA-Z]+"            # LaTeX commands e.g. \frac
            r"|\b(?:sqrt|log|sin|cos|tan|integral|derivative|matrix"
            r"|mathematical|mathematics|formula|equation|calculus"
            r"|algebra|geometry|probability|statistic|statistics"
            r"|theorem|lemma|proof|derivation|factorial|eigenvalue"
            r"|gradient|divergence|vector|scalar)\b)"
        )
        math_hits = len(math_pattern.findall(query.lower()))

        return QueryFeatures(
            word_count         = len(tokens),
            char_count         = len(query),
            sentence_count     = len(sentences),
            reasoning_keywords = reasoning_hits,
            coding_keywords    = coding_hits,
            math_indicators    = math_hits,
            question_marks     = query.count("?"),
            has_code_block     = "```" in query,
        )

    # ------------------------------------------------------------------
    # Task-type detection
    # ------------------------------------------------------------------

    @staticmethod
    def _detect_task_type(query: str, features: QueryFeatures) -> TaskType:
        """
        Apply ordered rules; the first match wins.

        Rule priority (highest → lowest):
        1. Coding  – code block present OR ≥ 2 coding keyword hits
        2. Mathematics  – ≥ 2 math indicators
        3. Summarization  – summarization keyword present
        4. Reasoning  – ≥ 2 reasoning keyword hits
        5. Explanation  – explanation keyword present
        6. Factual  – factual keyword present AND short query
        7. General  – fallback
        """
        q_lower = query.lower()
        words   = set(q_lower.split())

        # 1. Coding
        if features.has_code_block or features.coding_keywords >= 2:
            return TaskType.CODING

        # 2. Mathematics
        if features.math_indicators >= 2:
            return TaskType.MATHEMATICS

        # 3. Summarization
        if words & _SUMMARIZATION_KEYWORDS:
            return TaskType.SUMMARIZATION

        # 4. Reasoning
        if features.reasoning_keywords >= 2:
            return TaskType.REASONING

        # 5. Explanation
        explanation_phrases = ("explain", "describe", "clarify", "elaborate",
                               "how does", "how do", "walk me through")
        if any(phrase in q_lower for phrase in explanation_phrases):
            return TaskType.EXPLANATION

        # 6. Factual (short, starts with a question word)
        if words & _FACTUAL_KEYWORDS and features.word_count <= 20:
            return TaskType.FACTUAL

        # 7. Fallback
        return TaskType.GENERAL

    # ------------------------------------------------------------------
    # Complexity classification
    # ------------------------------------------------------------------

    @staticmethod
    def _classify_complexity(
        features: QueryFeatures,
        task_type: TaskType,
    ) -> tuple[Complexity, list[str]]:
        """
        Score-based complexity classification.

        Returns the ``Complexity`` tier AND a list of human-readable signal
        descriptions so ``_build_explanation`` can report exactly what fired.

        Scoring rules
        -------------
        Length signals  (word count):
            ≥ _HIGH_WORD_MIN words          → +2
            ≥ _LOW_WORD_MAX  words          → +1
            < _LOW_WORD_MAX  words          → +0

        Task-type signal:
            task_type == EXPLANATION        → +1
            (explanation queries require substantive coverage even when short)

        Reasoning-keyword signal:
            ≥ _HIGH_REASON_MIN keywords     → +2
            1 .. _HIGH_REASON_MIN-1 kw      → +1

        Math signal:
            ≥ _HIGH_MATH_MIN indicators     → +1

        Combined reasoning + math signal:
            ≥ 1 reasoning keyword AND
            ≥ 1 math indicator              → +1 extra
            (rewards cross-domain queries that pair analytical
             requirements with mathematical formalism)

        Coding complexity:
            code block AND ≥ 3 sentences    → +1

        Thresholds:
            score ≥ 2  →  HIGH
            score == 1 →  MEDIUM
            score ≤ 0  →  LOW
        """
        score = 0
        signals: list[str] = []

        # --- Length ---
        if features.word_count >= _HIGH_WORD_MIN:
            score += 2
            signals.append(f"long query ({features.word_count} words ≥ {_HIGH_WORD_MIN})")
        elif features.word_count >= _LOW_WORD_MAX:
            score += 1
            signals.append(f"medium-length query ({features.word_count} words ≥ {_LOW_WORD_MAX})")
        else:
            signals.append(f"short query ({features.word_count} words < {_LOW_WORD_MAX})")

        # --- Explanation task ---
        # An explanation query requires substantive coverage even when concise.
        # Only add this signal when the query is SHORT (below the length threshold);
        # a longer explanation query already earns +1 from the length signal and
        # does not need a second boost here.
        if task_type == TaskType.EXPLANATION and features.word_count < _LOW_WORD_MAX:
            score += 1
            signals.append("short explanation task (requires substantive response despite brevity)")

        # --- Reasoning keywords ---
        if features.reasoning_keywords >= _HIGH_REASON_MIN:
            score += 2
            signals.append(
                f"many reasoning keywords ({features.reasoning_keywords} ≥ {_HIGH_REASON_MIN})"
            )
        elif features.reasoning_keywords > _LOW_REASON_MAX:
            score += 1
            signals.append(
                f"{features.reasoning_keywords} reasoning keyword(s)"
            )

        # --- Math ---
        if features.math_indicators >= _HIGH_MATH_MIN:
            score += 1
            signals.append(
                f"multiple math indicators ({features.math_indicators} ≥ {_HIGH_MATH_MIN})"
            )
        elif features.math_indicators == 1:
            signals.append("1 math indicator")

        # --- Combined reasoning + math (cross-domain complexity) ---
        if features.reasoning_keywords >= 1 and features.math_indicators >= 1:
            score += 1
            signals.append(
                "combined analytical+mathematical requirement (reasoning keyword + math indicator)"
            )

        # --- Coding complexity ---
        if features.has_code_block and features.sentence_count >= 3:
            score += 1
            signals.append("code block with multi-sentence context")

        if score >= 2:
            return Complexity.HIGH, signals
        if score == 1:
            return Complexity.MEDIUM, signals
        return Complexity.LOW, signals

    # ------------------------------------------------------------------
    # Human-readable explanation
    # ------------------------------------------------------------------

    @staticmethod
    def _build_explanation(
        task_type: TaskType,
        complexity: Complexity,
        features: QueryFeatures,
        signals: list[str],
    ) -> str:
        reasons: list[str] = []

        # Task-type rationale
        type_reasons = {
            TaskType.CODING:         "contains coding keywords or a code block",
            TaskType.MATHEMATICS:    "contains mathematical expressions or symbols",
            TaskType.SUMMARIZATION:  "contains summarization keywords",
            TaskType.REASONING:      "contains multiple reasoning or analytical keywords",
            TaskType.EXPLANATION:    "contains explanation-request phrases",
            TaskType.FACTUAL:        "is a short factual question",
            TaskType.GENERAL:        "did not match any specific task pattern",
        }
        reasons.append(
            f"Classified as '{task_type.value}' because the query "
            f"{type_reasons[task_type]}."
        )

        # Complexity rationale – list every signal that fired
        signal_text = "; ".join(signals) if signals else "no strong signals"
        reasons.append(
            f"Complexity is {complexity.value} "
            f"(signals: {signal_text})."
        )

        reasons.append("Analysis method: heuristic (rule-based, not probabilistic).")
        return "  ".join(reasons)
