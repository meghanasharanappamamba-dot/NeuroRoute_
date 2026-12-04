"""
Cost Estimator – NeuroRoute Phase 9 / 10.

Computes ESTIMATED commercial inference costs from token usage.

Important disclaimers
---------------------
* These are ESTIMATES based on publicly listed prices at a specific date.
  They are NOT actual charges, actual savings, or actual billing amounts.
* The snapshot below is PROVISIONAL and was obtained from the Groq
  supported-models page on 2025-06.  Prices change without notice.
  Verify at https://console.groq.com/docs/models before financial
  reporting.  Older Groq model cards may show different GPT-OSS prices;
  this file uses the rates from the models page, not the model cards.
* Historical cost records already in the database are NOT silently
  rewritten when this file changes.  Existing rows retain the cost figure
  computed with the pricing that was active when the request was made.
* When token usage is unavailable (None), cost is returned as None —
  never fabricated as 0.
* Mock provider responses produce None cost — they carry no commercial charge.

Source: https://console.groq.com/docs/models  (retrieved 2025-06)
"""

from __future__ import annotations

from typing import Optional

# ---------------------------------------------------------------------------
# Pricing table
# ---------------------------------------------------------------------------
# Prices are in USD per million tokens.
# Format: model_id → {"input": float|None, "output": float|None,
#                      "source": str, "date": str, "note": str}
#
# None prices mean "not publicly listed" — estimate_cost() returns None
# for those entries rather than fabricating a 0 cost.
#
# PROVISIONAL SNAPSHOT — verify at provider before trusting for billing.

_PRICING: dict[str, dict] = {
    # Source: https://console.groq.com/docs/models  — 2025-06 snapshot
    # Note: older model-card pages show conflicting GPT-OSS prices.
    # The rates below are from the models overview page (the canonical
    # pricing reference).  Mark as provisional until manually confirmed.
    "openai/gpt-oss-20b": {
        "input":  0.17,     # USD / million input tokens  — PROVISIONAL, verify at source
        "output": 0.36,     # USD / million output tokens — PROVISIONAL, verify at source
        "source": "https://console.groq.com/docs/models",
        "date":   "2025-06",
        "note":   "PROVISIONAL snapshot from models overview page 2025-06. "
                  "Conflicts with some model-card pages; verify before billing use.",
    },
    "qwen/qwen3.8-27b": {
        "input":  0.80,     # USD / million input tokens  — PROVISIONAL, verify at source
        "output": 4.00,     # USD / million output tokens — PROVISIONAL, verify at source
        "source": "https://console.groq.com/docs/models",
        "date":   "2025-06",
        "note":   "PROVISIONAL snapshot from models overview page 2025-06.",
    },
    "openai/gpt-oss-120b": {
        "input":  0.33,     # USD / million input tokens  — PROVISIONAL, verify at source
        "output": 0.71,     # USD / million output tokens — PROVISIONAL, verify at source
        "source": "https://console.groq.com/docs/models",
        "date":   "2025-06",
        "note":   "PROVISIONAL snapshot from models overview page 2025-06. "
                  "Conflicts with some model-card pages; verify before billing use.",
    },
}

PRICING_DISCLAIMER = (
    "Cost figures are ESTIMATES based on a PROVISIONAL pricing snapshot "
    "(source: https://console.groq.com/docs/models, retrieved 2025-06). "
    "They are NOT actual charges or actual savings. "
    "Prices may have changed. Verify current prices at the provider's "
    "pricing page before any financial reporting. "
    "Historical records in the database are not retroactively rewritten "
    "when pricing is updated."
)


# ---------------------------------------------------------------------------
# Estimator
# ---------------------------------------------------------------------------


class CostEstimator:
    """
    Computes estimated inference cost from token usage.

    Usage::

        est = CostEstimator()
        cost = est.estimate_cost(
            model_id="openai/gpt-oss-20b",
            prompt_tokens=500,
            completion_tokens=200,
        )
        # cost is None if the model price is unknown or tokens are None.
    """

    def estimate_cost(
        self,
        model_id:          Optional[str],
        prompt_tokens:     Optional[int],
        completion_tokens: Optional[int],
    ) -> Optional[float]:
        """
        Return the estimated cost in USD for one inference call.

        Returns None when:
        - model_id is None or unknown
        - prompt_tokens or completion_tokens are None
        - the model's input or output price is not listed

        Never returns 0 for a missing price — that would fabricate data.

        Parameters
        ----------
        model_id:
            The specific model identifier (e.g. ``"openai/gpt-oss-20b"``).
        prompt_tokens:
            Number of input tokens consumed.
        completion_tokens:
            Number of output tokens generated.
        """
        if model_id is None:
            return None
        if prompt_tokens is None or completion_tokens is None:
            return None

        pricing = _PRICING.get(model_id)
        if pricing is None:
            return None

        input_price  = pricing.get("input")
        output_price = pricing.get("output")

        if input_price is None or output_price is None:
            return None

        # Prices are per million tokens.
        cost = (prompt_tokens * input_price + completion_tokens * output_price) / 1_000_000
        return round(cost, 8)

    def estimate_cost_for_attempts(
        self,
        attempts: list[dict],
    ) -> tuple[Optional[float], Optional[str]]:
        """
        Aggregate estimated cost across all attempts in a request.

        Parameters
        ----------
        attempts:
            The ``attempt_history`` list from ChatResponse.  Each entry
            must contain ``model_id``, ``prompt_tokens``, ``completion_tokens``.

        Returns
        -------
        (total_cost_usd, cost_model_id)
            ``total_cost_usd`` is None when no attempt has a known cost.
            ``cost_model_id`` is the first model for which a price was found
            (all models are listed in attempt_history).
        """
        total: Optional[float] = None
        cost_model_id: Optional[str] = None

        for attempt in (attempts or []):
            mid   = attempt.get("model_id")
            pt    = attempt.get("prompt_tokens")
            ct    = attempt.get("completion_tokens")
            cost  = self.estimate_cost(mid, pt, ct)
            if cost is not None:
                total = (total or 0.0) + cost
                if cost_model_id is None:
                    cost_model_id = mid

        return total, cost_model_id

    def known_models(self) -> list[str]:
        """Return model IDs for which at least input + output prices are listed."""
        return [
            mid for mid, p in _PRICING.items()
            if p.get("input") is not None and p.get("output") is not None
        ]

    def pricing_info(self, model_id: str) -> Optional[dict]:
        """Return the full pricing entry for *model_id*, or None if unknown."""
        return _PRICING.get(model_id)

    @staticmethod
    def disclaimer() -> str:
        return PRICING_DISCLAIMER
