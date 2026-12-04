"""
Quality Verifier – NeuroRoute Phase 8.

Applies a set of independent heuristic signals to judge whether a provider
response is adequate for the query it was answering.  Returns a structured
QualityResult with a score in [0.0, 1.0], an overall pass/fail status, the
individual signal values, and human-readable failure reasons.

Design rules
------------
* Every signal is a simple, deterministic, locally-computed check.  No
  external calls, no model calls, no blocking I/O.
* Short but correct answers are NOT penalised.  Factual queries ("What is
  RAM?") expect one-to-three sentence answers; penalising them for brevity
  would inflate false-escalation rates.
* The score is a heuristic estimate, not factual accuracy, calibrated
  confidence, or semantic correctness.  It is explicitly labelled as such
  in every output field.
* Safety refusals and legitimate uncertainty statements are detected and
  excluded from the "too short" penalty.

Scoring methodology
-------------------
Score starts at 1.0 and each failing signal deducts a fixed penalty:

  Signal                 Penalty    Notes
  ─────────────────────  ────────   ─────────────────────────────────────────
  empty_response         -1.0       Fatal; no further checks run.
  truncated              -0.30      finish_reason == "length" or char limit hit.
  too_short              -0.25      < SHORT_THRESHOLD words AND not a known
                                    acceptable short pattern (factual, refusal,
                                    uncertainty).
  no_query_overlap       -0.25      Zero significant query words appear in
                                    response (likely off-topic).
  unclosed_code_block    -0.20      Odd number of ``` fences → unfinished code.
  excessive_repetition   -0.15      Any 6+ word phrase repeated 4+ times.
  task_coverage          -0.15      Task-type-specific keyword entirely absent
                                    (e.g. no code at all in a coding response).

Maximum total deduction is capped so the score never goes below 0.0.
Threshold default: 0.70 (configurable via QUALITY_THRESHOLD env var).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from backend.schemas import TaskType

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_QUALITY_THRESHOLD: float = 0.70

# A response shorter than this is treated as "too short" unless it matches
# one of the acceptable short-answer patterns.
SHORT_THRESHOLD_WORDS: int = 15

# Penalty weights — each key matches a signal name.
_PENALTIES: dict[str, float] = {
    "empty_response":       1.00,
    "truncated":            0.30,
    "too_short":            0.25,
    "no_query_overlap":     0.25,
    "unclosed_code_block":  0.20,
    "excessive_repetition": 0.15,
    "task_coverage":        0.15,
}

# Patterns that mark a response as a legitimate short answer.
# These prevent penalising correct one-sentence factual answers,
# safety refusals, and honest "I don't know" responses.
_ACCEPTABLE_SHORT_PATTERNS: list[re.Pattern] = [
    re.compile(r"\bsorry\b.*\bcannot\b",    re.I),
    re.compile(r"\bcannot\b.*\bhelp\b",     re.I),
    re.compile(r"\bi\b.*\bdon.?t know\b",   re.I),
    re.compile(r"\buncertain\b",            re.I),
    re.compile(r"\bno information\b",       re.I),
    re.compile(r"\brefuse\b",               re.I),
    re.compile(r"\bapologi",                re.I),
    re.compile(r"\bas an ai\b",             re.I),
]

# Stop-words excluded from query-overlap calculation.
_STOP_WORDS: frozenset[str] = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "could", "should", "may", "might", "shall", "can",
    "i", "you", "he", "she", "it", "we", "they", "what", "how",
    "why", "when", "where", "which", "who", "that", "this", "in",
    "on", "at", "to", "for", "of", "with", "by", "from", "and",
    "or", "but", "not", "no", "so", "if", "then", "than", "about",
    "me", "my", "your", "our", "their",
})

# Task-type coverage hints: for each task type, at least one of these
# patterns should appear in the response.
_TASK_COVERAGE: dict[TaskType, list[re.Pattern]] = {
    TaskType.CODING: [
        re.compile(r"```"),
        re.compile(r"\bdef\b"),
        re.compile(r"\bfunction\b", re.I),
        re.compile(r"\bclass\b"),
        re.compile(r"\bimport\b"),
        re.compile(r"\bcode\b", re.I),
        re.compile(r"\bimplementation\b", re.I),
    ],
    TaskType.MATHEMATICS: [
        re.compile(r"\$"),
        re.compile(r"\d[\+\-\*/\^]\d"),
        re.compile(r"\b(?:equation|formula|derivative|integral|proof|theorem|lemma|sum)\b", re.I),
        re.compile(r"\\frac|\\sqrt|\\sum|\\int"),
    ],
    TaskType.REASONING: [
        re.compile(r"\b(?:because|therefore|thus|since|however|although|conclude|reason|argument|evidence|implies)\b", re.I),
    ],
    # Other task types do not have strict coverage requirements.
}


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class QualityResult:
    """
    Result of a single quality verification run.

    Fields
    ------
    score
        Heuristic score in [0.0, 1.0].
        **This is a heuristic estimate, not factual accuracy, semantic
        correctness, or calibrated confidence.**
    passed
        True when score >= threshold.
    threshold
        The threshold used for this result.
    signals
        Dict of signal_name → bool (True = problem detected).
    failure_reasons
        Human-readable list of active failure signals.
    word_count
        Word count of the response (informational).
    note
        Always set to the disclaimer about heuristic nature.
    """
    score:           float
    passed:          bool
    threshold:       float
    signals:         dict[str, bool]
    failure_reasons: list[str]
    word_count:      int
    note:            str = (
        "Quality score is a heuristic estimate based on structural signals. "
        "It is NOT factual accuracy, semantic correctness, or calibrated confidence."
    )


def _is_single_complete_sentence(text: str) -> bool:
    """
    Return True if *text* looks like a single, fully-punctuated sentence
    with at least 3 words.

    Used to avoid penalising correct concise factual answers such as
    "RAM stands for Random Access Memory." — these are complete and correct
    even though they fall below SHORT_THRESHOLD_WORDS.  Single-word or
    two-word answers (e.g. "Yes." or "No, thanks.") are NOT exempted.
    """
    stripped = text.strip()
    if not stripped or stripped[-1] not in ".!?":
        return False
    # Must contain at least 3 words to be considered a complete factual answer.
    if len(stripped.split()) < 3:
        return False
    sentences = [s for s in re.split(r"[.!?]+", stripped) if s.strip()]
    return len(sentences) == 1


# ---------------------------------------------------------------------------
# Verifier
# ---------------------------------------------------------------------------


class QualityVerifier:
    """
    Applies independent heuristic signals to a provider response.

    Stateless — safe to share across threads and requests.

    Usage::

        verifier = QualityVerifier(threshold=0.70)
        result   = verifier.verify(
            query="Explain backpropagation.",
            response="...",
            task_type=TaskType.EXPLANATION,
            is_truncated=False,
            finish_reason="stop",
        )
        if not result.passed:
            # consider escalation
    """

    def __init__(self, threshold: float = DEFAULT_QUALITY_THRESHOLD) -> None:
        if not (0.0 <= threshold <= 1.0):
            raise ValueError(f"threshold must be in [0.0, 1.0], got {threshold}")
        self._threshold = threshold

    @property
    def threshold(self) -> float:
        return self._threshold

    def verify(
        self,
        query:        str,
        response:     str,
        task_type:    Optional[TaskType] = None,
        is_truncated: Optional[bool]     = None,
        finish_reason: Optional[str]     = None,
    ) -> QualityResult:
        """
        Run all quality signals and return a ``QualityResult``.

        Parameters
        ----------
        query:
            The original user query.
        response:
            The provider response text to evaluate.
        task_type:
            Detected task type (used for task-coverage signal).
        is_truncated:
            True when the provider reported finish_reason == "length".
        finish_reason:
            Raw finish_reason string from the provider.
        """
        signals:        dict[str, bool] = {}
        failure_reasons: list[str]      = []

        resp_stripped = (response or "").strip()
        resp_words    = resp_stripped.split()
        word_count    = len(resp_words)

        # -----------------------------------------------------------------
        # Signal 1: empty response — fatal, skip remaining signals
        # -----------------------------------------------------------------
        if not resp_stripped:
            signals["empty_response"]       = True
            signals["truncated"]            = False
            signals["too_short"]            = False
            signals["no_query_overlap"]     = False
            signals["unclosed_code_block"]  = False
            signals["excessive_repetition"] = False
            signals["task_coverage"]        = False
            failure_reasons.append("Response is empty.")
            return QualityResult(
                score           = 0.0,
                passed          = False,
                threshold       = self._threshold,
                signals         = signals,
                failure_reasons = failure_reasons,
                word_count      = 0,
            )

        signals["empty_response"] = False

        # -----------------------------------------------------------------
        # Signal 2: truncation
        # -----------------------------------------------------------------
        truncated = bool(is_truncated) or (finish_reason == "length")
        signals["truncated"] = truncated
        if truncated:
            failure_reasons.append("Response was truncated (hit token limit).")

        # -----------------------------------------------------------------
        # Signal 3: too short — only flag non-acceptable short answers
        # -----------------------------------------------------------------
        is_acceptable_short = (
            any(p.search(resp_stripped) for p in _ACCEPTABLE_SHORT_PATTERNS)
            or _is_single_complete_sentence(resp_stripped)
        )
        too_short = word_count < SHORT_THRESHOLD_WORDS and not is_acceptable_short
        signals["too_short"] = too_short
        if too_short:
            failure_reasons.append(
                f"Response is very short ({word_count} words) and does not "
                "match a known acceptable short-answer pattern."
            )

        # -----------------------------------------------------------------
        # Signal 4: no query overlap
        # -----------------------------------------------------------------
        query_tokens  = {
            re.sub(r"\W+", "", t.lower())
            for t in query.split()
            if t.lower() not in _STOP_WORDS and len(t) > 2
        }
        resp_token_set = {
            re.sub(r"\W+", "", t.lower())
            for t in resp_words
        }
        no_overlap = bool(query_tokens) and not (query_tokens & resp_token_set)
        signals["no_query_overlap"] = no_overlap
        if no_overlap:
            failure_reasons.append(
                "Response contains none of the significant query keywords "
                "(possible off-topic response)."
            )

        # -----------------------------------------------------------------
        # Signal 5: unclosed code block
        # -----------------------------------------------------------------
        fence_count = resp_stripped.count("```")
        unclosed    = (fence_count % 2) != 0
        signals["unclosed_code_block"] = unclosed
        if unclosed:
            failure_reasons.append(
                f"Response has an odd number of ``` fences ({fence_count}) "
                "— code block may be unfinished."
            )

        # -----------------------------------------------------------------
        # Signal 6: excessive repetition
        # -----------------------------------------------------------------
        repetition = _check_repetition(resp_stripped)
        signals["excessive_repetition"] = repetition
        if repetition:
            failure_reasons.append(
                "Response contains excessive phrase repetition, which may "
                "indicate a degenerate or incomplete generation."
            )

        # -----------------------------------------------------------------
        # Signal 7: task coverage
        # -----------------------------------------------------------------
        coverage_fail = False
        if task_type is not None and task_type in _TASK_COVERAGE:
            patterns = _TASK_COVERAGE[task_type]
            coverage_fail = not any(p.search(resp_stripped) for p in patterns)
        signals["task_coverage"] = coverage_fail
        if coverage_fail:
            failure_reasons.append(
                f"Response lacks expected structural markers for a "
                f"'{task_type.value}' task."
            )

        # -----------------------------------------------------------------
        # Score computation
        # -----------------------------------------------------------------
        total_deduction = sum(
            _PENALTIES[sig] for sig, fired in signals.items() if fired
        )
        score = max(0.0, round(1.0 - total_deduction, 4))

        # Hard-fail overrides: empty_response and truncated always produce
        # a failing result regardless of the numeric score, so a response
        # that is exactly at the threshold cannot sneak past when truncated.
        force_fail = signals.get("empty_response") or signals.get("truncated")

        return QualityResult(
            score           = score,
            passed          = (not force_fail) and (score >= self._threshold),
            threshold       = self._threshold,
            signals         = signals,
            failure_reasons = failure_reasons,
            word_count      = word_count,
        )

    def health_check(self) -> bool:
        return True


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _check_repetition(text: str, phrase_len: int = 6, repeat_count: int = 4) -> bool:
    """
    Return True if any contiguous phrase of ``phrase_len`` words
    appears at least ``repeat_count`` times in *text*.

    Uses a sliding window over word tokens for efficiency.
    """
    words = text.lower().split()
    if len(words) < phrase_len * repeat_count:
        return False

    counts: dict[tuple, int] = {}
    for i in range(len(words) - phrase_len + 1):
        phrase = tuple(words[i : i + phrase_len])
        counts[phrase] = counts.get(phrase, 0) + 1
        if counts[phrase] >= repeat_count:
            return True
    return False


def is_refusal_response(text: str) -> bool:
    """
    Return True when the response text itself is a safety or policy refusal.

    Used by the escalation logic to prevent re-routing a legitimate refusal
    to a higher model tier — the higher model would almost certainly return
    the same refusal, consuming extra quota for no benefit.

    Detection is intentionally conservative: at least one of the well-known
    refusal phrases must match.  Ordinary short answers are not affected.
    """
    if not text or not text.strip():
        return False
    return any(p.search(text) for p in _ACCEPTABLE_SHORT_PATTERNS)
