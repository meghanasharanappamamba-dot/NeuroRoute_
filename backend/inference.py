"""
Inference Service – NeuroRoute Phase 4 / 5.

Connects the three upstream components into a single pipeline:

    QueryAnalyzer → RoutingEngine → LLMProvider

Phase 4: measures provider-call latency with time.perf_counter().
Phase 5: also measures total pipeline latency and threads the extended
         ProviderResponse fields (model_id, token usage, provider_latency_ms)
         through to ChatResponse.

Design rules
------------
* ``InferenceService`` owns one provider instance.  Swapping the provider
  (e.g. from mock to Groq) requires changing only the constructor call in
  main.py — nothing else here changes.
* ``latency_ms`` preserves its Phase 4 semantics: the wall-clock time for
  the provider call only.
* ``total_latency_ms`` is new in Phase 5: the wall-clock time for the
  entire pipeline (analysis + routing + provider call).
* No latency figures are fabricated.  All Optional fields in ChatResponse
  are populated only from the ProviderResponse — None for mock, real
  values for Groq.
"""

import time

from backend.providers.base import LLMProvider, ProviderError, ProviderResponse
from backend.router.analyzer import QueryAnalyzer
from backend.router.decision_engine import RoutingEngine
from backend.schemas import ChatResponse


class InferenceService:
    """
    Orchestrates the full query-to-response pipeline.

    Usage::

        from backend.providers.mock_provider import MockLLMProvider

        service = InferenceService(provider=MockLLMProvider())
        result  = service.run("Explain backpropagation.")
        # result.is_mock is True, latency_ms is measured, extended fields are None
    """

    def __init__(self, provider: LLMProvider) -> None:
        self._analyzer = QueryAnalyzer()
        self._engine   = RoutingEngine()
        self._provider = provider

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, query: str) -> ChatResponse:
        """
        Run the full inference pipeline for *query*.

        Steps
        -----
        1. Validate and analyze the query (analyzer).
        2. Decide which route to use (routing engine).
        3. Call the provider and measure wall-clock latency.
        4. Assemble and return a ``ChatResponse``.

        ``latency_ms``       — provider call only (Phase 4 semantics preserved).
        ``provider_latency_ms`` — provider's own measurement when available.
        ``total_latency_ms`` — full pipeline from step 1 through step 3.

        Raises
        ------
        ValueError
            Empty / whitespace query or missing routing policy.
        ProviderError
            Unrecoverable provider failure.
        """
        # Total pipeline timer starts before analysis
        t_total_start = time.perf_counter()

        # Step 1: analyze
        analysis = self._analyzer.analyze(query)

        # Step 2: route
        decision = self._engine.decide(analysis)

        # Step 3: generate — also time just the provider call
        t_provider_start = time.perf_counter()
        provider_response: ProviderResponse = self._provider.generate(
            query, decision.selected_route
        )
        t_provider_end = time.perf_counter()

        t_total_end = time.perf_counter()

        latency_ms       = round((t_provider_end - t_provider_start) * 1000.0, 3)
        total_latency_ms = round((t_total_end    - t_total_start)    * 1000.0, 3)

        # Step 4: assemble — pass extended fields through from ProviderResponse
        return ChatResponse(
            query               = query,
            response            = provider_response.text,
            task_type           = decision.task_type,
            complexity          = decision.complexity,
            selected_route      = decision.selected_route,
            model_tier          = decision.model_tier,
            routing_reason      = decision.routing_reason,
            provider            = provider_response.provider,
            is_mock             = provider_response.is_mock,
            latency_ms          = latency_ms,
            # Extended – None for mock, real values for Groq
            model_id            = provider_response.model_id,
            prompt_tokens       = provider_response.prompt_tokens,
            completion_tokens   = provider_response.completion_tokens,
            total_tokens        = provider_response.total_tokens,
            provider_latency_ms = provider_response.provider_latency_ms,
            total_latency_ms    = total_latency_ms,
        )

    # ------------------------------------------------------------------
    # Health check
    # ------------------------------------------------------------------

    def health_check(self) -> bool:
        """Return True if the provider reports itself healthy."""
        try:
            return self._provider.health_check()
        except Exception:
            return False
