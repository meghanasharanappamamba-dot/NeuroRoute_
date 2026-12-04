"""
Tests for the heuristic QueryAnalyzer and POST /analyze endpoint.

Covers:
- Direct QueryAnalyzer unit tests (simple, medium, complex, invalid)
- Task-type detection for each category
- Complexity tier boundaries
- Feature extraction accuracy
- POST /analyze via TestClient (valid + invalid requests)
- Health endpoint reflects real query_analyzer status
"""

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.router.analyzer import QueryAnalyzer
from backend.schemas import Complexity, TaskType

client = TestClient(app)
analyzer = QueryAnalyzer()


# ===========================================================================
# Helpers
# ===========================================================================


def analyze(query: str):
    """Convenience wrapper around the analyzer."""
    return analyzer.analyze(query)


# ===========================================================================
# Input validation
# ===========================================================================


class TestInputValidation:
    def test_empty_string_raises(self):
        with pytest.raises(ValueError, match="empty"):
            analyzer.analyze("")

    def test_whitespace_only_raises(self):
        with pytest.raises(ValueError, match="empty"):
            analyzer.analyze("   \t\n  ")

    def test_valid_query_does_not_raise(self):
        result = analyze("What is the capital of France?")
        assert result is not None


# ===========================================================================
# Task-type detection
# ===========================================================================


class TestTaskTypeDetection:
    def test_factual_query(self):
        result = analyze("What is the capital of France?")
        assert result.task_type == TaskType.FACTUAL

    def test_explanation_query(self):
        result = analyze("Explain how photosynthesis works.")
        assert result.task_type == TaskType.EXPLANATION

    def test_summarization_query(self):
        result = analyze("Please summarize the following article for me.")
        assert result.task_type == TaskType.SUMMARIZATION

    def test_coding_query_via_keywords(self):
        result = analyze("Write a Python function to reverse a string.")
        assert result.task_type == TaskType.CODING

    def test_coding_query_via_code_block(self):
        result = analyze("What does this code do?\n```\nprint('hello')\n```")
        assert result.task_type == TaskType.CODING

    def test_mathematics_query(self):
        result = analyze("What is the integral of x^2 and the sqrt of 144?")
        assert result.task_type == TaskType.MATHEMATICS

    def test_reasoning_query(self):
        result = analyze(
            "Compare and contrast renewable and fossil fuels. "
            "Analyze the environmental implications and evaluate which is better."
        )
        assert result.task_type == TaskType.REASONING

    def test_general_fallback(self):
        result = analyze("Tell me something interesting.")
        assert result.task_type == TaskType.GENERAL


# ===========================================================================
# Complexity classification
# ===========================================================================


class TestComplexityClassification:
    def test_simple_query_is_low(self):
        result = analyze("Who invented the telephone?")
        assert result.complexity == Complexity.LOW

    def test_medium_query(self):
        # 14 words, EXPLANATION task type, no reasoning keywords.
        # Length(+1) brings score to 1 → MEDIUM.
        result = analyze(
            "How does a neural network learn from data during the training process?"
        )
        assert result.complexity == Complexity.MEDIUM

    def test_complex_query_is_high(self):
        # Long query with multiple reasoning keywords
        result = analyze(
            "Analyze and compare the economic implications of renewable energy "
            "adoption versus continued fossil fuel dependency. Evaluate the "
            "long-term consequences for developing nations, and argue which "
            "policy approach would be most effective given current climate targets. "
            "Consider trade-offs in infrastructure costs, employment, and "
            "geopolitical stability. Conclude with a justified recommendation."
        )
        assert result.complexity == Complexity.HIGH


# ===========================================================================
# Feature extraction
# ===========================================================================


class TestFeatureExtraction:
    def test_word_count(self):
        result = analyze("one two three four five")
        assert result.features.word_count == 5

    def test_char_count(self):
        query = "hello world"
        result = analyze(query)
        assert result.features.char_count == len(query)

    def test_question_mark_count(self):
        result = analyze("What is this? And that? Really?")
        assert result.features.question_marks == 3

    def test_code_block_detected(self):
        result = analyze("Review this:\n```python\nprint('hi')\n```")
        assert result.features.has_code_block is True

    def test_no_code_block(self):
        result = analyze("Explain recursion in simple terms.")
        assert result.features.has_code_block is False

    def test_math_indicators_detected(self):
        result = analyze("Calculate the sqrt of 144 and the integral of x^2.")
        assert result.features.math_indicators >= 2

    def test_reasoning_keywords_counted(self):
        result = analyze("Analyze, compare, and evaluate these options.")
        assert result.features.reasoning_keywords >= 2

    def test_coding_keywords_counted(self):
        result = analyze("Write a Python function using a loop and array.")
        assert result.features.coding_keywords >= 2


# ===========================================================================
# Analysis method and explanation
# ===========================================================================


class TestAnalysisMetadata:
    def test_analysis_method_is_heuristic(self):
        result = analyze("What is gravity?")
        assert result.analysis_method == "heuristic"

    def test_explanation_is_non_empty(self):
        result = analyze("What is gravity?")
        assert len(result.explanation) > 0

    def test_explanation_mentions_heuristic(self):
        result = analyze("What is gravity?")
        assert "heuristic" in result.explanation.lower()

    def test_explanation_mentions_complexity(self):
        result = analyze("What is gravity?")
        assert result.complexity.value in result.explanation


# ===========================================================================
# POST /analyze endpoint
# ===========================================================================


class TestAnalyzeEndpoint:
    def test_valid_query_returns_200(self):
        resp = client.post("/analyze", json={"query": "What is Python?"})
        assert resp.status_code == 200

    def test_response_has_required_fields(self):
        body = client.post("/analyze", json={"query": "Explain recursion."}).json()
        for field in ("task_type", "complexity", "features", "analysis_method", "explanation"):
            assert field in body, f"Missing field: {field}"

    def test_empty_query_returns_422(self):
        resp = client.post("/analyze", json={"query": ""})
        assert resp.status_code == 422

    def test_whitespace_query_returns_422(self):
        resp = client.post("/analyze", json={"query": "   "})
        assert resp.status_code == 422

    def test_missing_query_field_returns_422(self):
        resp = client.post("/analyze", json={})
        assert resp.status_code == 422

    def test_analysis_method_in_response(self):
        body = client.post("/analyze", json={"query": "What is a compiler?"}).json()
        # Phase 7C: analysis_method is "hybrid" when the ML classifier is wired
        # (startup default), or "heuristic" in pure-heuristic mode.
        assert body["analysis_method"] in ("heuristic", "hybrid", "ml_classifier")

    def test_complexity_is_valid_tier(self):
        body = client.post("/analyze", json={"query": "What is a compiler?"}).json()
        assert body["complexity"] in ("LOW", "MEDIUM", "HIGH")

    def test_task_type_is_valid(self):
        valid_types = {"factual", "explanation", "summarization",
                       "coding", "mathematics", "reasoning", "general"}
        body = client.post("/analyze", json={"query": "What is a compiler?"}).json()
        assert body["task_type"] in valid_types


# ===========================================================================
# Health endpoint – updated behavior
# ===========================================================================


class TestHealthUpdated:
    def test_query_analyzer_reports_ok(self):
        body = client.get("/health").json()
        assert body["components"]["query_analyzer"] == "ok"

    def test_unimplemented_components_not_reported_as_ok(self):
        body = client.get("/health").json()
        # Phase 3: routing_engine is now live → "ok".
        # provider_registry and cost_tracker are still stubs → must NOT be "ok".
        assert body["components"]["routing_engine"]    == "ok"
        assert body["components"]["provider_registry"] != "ok"
        assert body["components"]["cost_tracker"]      != "ok"

    def test_overall_status_is_degraded_while_stubs_remain(self):
        body = client.get("/health").json()
        assert body["status"] == "degraded"


# ===========================================================================
# Regression tests – complexity classification fixes
# ===========================================================================


class TestComplexityRegressions:
    """
    Guard against previously observed misclassifications.

    Root cause of original bug:
    - 'mathematical' was not a math indicator (only symbols / LaTeX matched).
    - reasoning_keywords=1 + math_indicators=0 → score=1 → MEDIUM.
    - Fix: added math-domain vocabulary to the math pattern; added a
      combined reasoning+math signal (+1 when both ≥ 1).
    """

    # --- The original failing case ---

    def test_compare_with_mathematical_reasoning_is_high(self):
        """Regression: 'Compare CNN, RNN and Transformers with mathematical reasoning.'
        was misclassified as MEDIUM; must be HIGH."""
        result = analyze(
            "Compare CNN, RNN and Transformers with mathematical reasoning."
        )
        assert result.complexity == Complexity.HIGH

    # --- Combined reasoning + math produces HIGH regardless of length ---

    def test_short_proof_query_is_high(self):
        """A short query that requests a formal proof must be HIGH."""
        result = analyze("Prove the fundamental theorem of calculus.")
        assert result.complexity == Complexity.HIGH

    def test_derive_formula_is_high(self):
        """Asking to derive a formula combines reasoning + math → HIGH."""
        result = analyze("Derive the quadratic formula from first principles.")
        assert result.complexity == Complexity.HIGH

    def test_mathematical_analysis_is_high(self):
        """'mathematical' as a modifier recognised as math indicator; combined with
        a reasoning keyword ('analysis') it must score HIGH."""
        result = analyze("Provide a mathematical analysis of gradient descent.")
        assert result.complexity == Complexity.HIGH

    # --- Multi-domain comparison with reasoning → HIGH ---

    def test_compare_with_reasoning_across_domains_is_high(self):
        result = analyze(
            "Compare transformer and recurrent architectures with reasoning "
            "about their mathematical properties."
        )
        assert result.complexity == Complexity.HIGH

    # --- Simple comparisons stay MEDIUM ---

    def test_basic_comparison_stays_medium(self):
        """A plain comparison without formal-reasoning demands must remain MEDIUM."""
        result = analyze("Compare Python and JavaScript for web development.")
        assert result.complexity == Complexity.MEDIUM

    def test_basic_explanation_stays_medium(self):
        """'How does a convolutional neural network process an image?' is 9 words.
        It's a short EXPLANATION query → EXPLANATION signal fires (+1) → MEDIUM.
        This is correct: asking how a CNN processes an image is substantive."""
        result = analyze(
            "How does a convolutional neural network process an image?"
        )
        assert result.complexity == Complexity.MEDIUM

    # --- Simple factual questions stay LOW ---

    def test_simple_factual_stays_low(self):
        result = analyze("Who invented Python?")
        assert result.complexity == Complexity.LOW

    def test_very_short_question_stays_low(self):
        result = analyze("What is TCP?")
        assert result.complexity == Complexity.LOW

    # --- Math-domain vocabulary is now detected ---

    def test_mathematical_adjective_counted_as_math_indicator(self):
        """'mathematical' must register as a math indicator after the fix."""
        result = analyze("Give a mathematical proof of this claim.")
        assert result.features.math_indicators >= 1

    def test_calculus_counted_as_math_indicator(self):
        result = analyze("Explain the role of calculus in machine learning.")
        assert result.features.math_indicators >= 1

    def test_theorem_counted_as_math_indicator(self):
        result = analyze("State and prove Bayes theorem.")
        assert result.features.math_indicators >= 1

    # --- Explanation field lists the signals that fired ---

    def test_explanation_names_combined_signal(self):
        """When both reasoning and math signals fire, the explanation must say so."""
        result = analyze(
            "Compare CNN, RNN and Transformers with mathematical reasoning."
        )
        assert "combined" in result.explanation.lower() or "math" in result.explanation.lower()

    def test_explanation_always_contains_complexity_tier(self):
        for query in [
            "What is 2+2?",
            "How does HTTP work?",
            "Prove Fermat's last theorem using algebraic geometry.",
        ]:
            result = analyze(query)
            assert result.complexity.value in result.explanation


# ===========================================================================
# Regression tests – explanation-task complexity fix
# ===========================================================================


class TestExplanationComplexity:
    """
    Root cause: _classify_complexity received only QueryFeatures, not task_type.
    Explanation queries had no complexity signal when short and keyword-free,
    so they scored 0 → LOW.

    Fix: pass task_type into _classify_complexity; EXPLANATION contributes +1,
    lifting concise explanation queries to MEDIUM while leaving definitions
    (FACTUAL) and advanced reasoning (HIGH) unaffected.
    """

    # --- The originally failing case ---

    def test_explain_neural_networks_is_medium(self):
        """Regression: 'Explain how neural networks work.' was LOW; must be MEDIUM."""
        result = analyze("Explain how neural networks work.")
        assert result.complexity == Complexity.MEDIUM

    # --- Other concise explanation queries must also be MEDIUM ---

    def test_explain_http_is_medium(self):
        result = analyze("Explain how HTTP works.")
        assert result.complexity == Complexity.MEDIUM

    def test_describe_recursion_is_medium(self):
        result = analyze("Describe how recursion works in programming.")
        assert result.complexity == Complexity.MEDIUM

    def test_explain_transformer_is_medium(self):
        result = analyze("Explain how a transformer model works.")
        assert result.complexity == Complexity.MEDIUM

    # --- Simple definitions stay LOW (FACTUAL, not EXPLANATION) ---

    def test_what_is_ram_stays_low(self):
        """Regression: 'What is RAM?' must stay LOW."""
        result = analyze("What is RAM?")
        assert result.complexity == Complexity.LOW

    def test_what_is_tcp_stays_low(self):
        result = analyze("What is TCP?")
        assert result.complexity == Complexity.LOW

    def test_who_invented_python_stays_low(self):
        result = analyze("Who invented Python?")
        assert result.complexity == Complexity.LOW

    # --- Explanation + reasoning keywords can still reach HIGH ---

    def test_explain_with_reasoning_is_high(self):
        """An explanation that also demands reasoning/analysis can be HIGH."""
        result = analyze(
            "Explain and analyze why transformer models outperform RNNs, "
            "evaluating the mathematical implications for sequence modeling."
        )
        assert result.complexity == Complexity.HIGH

    # --- explanation_task signal is named in the explanation field ---

    def test_explanation_signal_in_output(self):
        result = analyze("Explain how neural networks work.")
        assert "explanation" in result.explanation.lower()

    # --- Previously passing HIGH cases are unaffected ---

    def test_compare_with_math_reasoning_still_high(self):
        result = analyze(
            "Compare CNN, RNN and Transformers with mathematical reasoning."
        )
        assert result.complexity == Complexity.HIGH
