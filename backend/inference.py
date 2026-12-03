"""
Inference Service – NeuroRoute Phase 4.

Connects the three upstream components into a single pipeline:

    QueryAnalyzer → RoutingEngine → LLMProvider

and measures the actual wall-clock time for the provider call with
``time.perf_counter()``.  No latency figures are fabricated.

Design rules
------------
* ``InferenceService`` owns one provider instance.  Swapping the provider
  (e.g. from mock to a real API) requires changing only the constructor
  call in main.py — nothing else in this file changes.
* ``ProviderError`` from the provider layer propagates up to main.py,
  which converts it to HTTP 502.
* ``ValueError`` from the analyzer or routing engine propagates up to
  main.py, which converts it to HTTP 400 / 500 respectively.
* Latency is measured around the provider call only (not around the
  analyzer or routing engine, which are both in-process and fast).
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

        service  = InferenceService(provider=MockLLMProvider())
        result   = service.run("Explain backpropagation.")
        # result is a ChatResponse with is_mock=True and a real latency_ms
    """

    def __init__(self, provider: LLMProvider) -> None:
        """
        Parameters
        ----------
        provider:
            Any ``LLMProvider`` implementation.  Pass ``MockLLMProvider()``
            during development; pass a real provider in production.
        """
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

        Parameters
        ----------
        query:
            The raw user query.  Must be non-empty after stripping
            whitespace; the analyzer raises ``ValueError`` otherwise.

        Returns
        -------
        ChatResponse
            Contains the provider response plus all metadata from the
            analyzer and routing engine.  ``latency_ms`` is the measured
            time for step 3 only, in milliseconds.

        Raises
        ------
        ValueError
            If the query is empty / whitespace-only (from the analyzer),
            or if no routing policy exists for the detected complexity
            (from the routing engine).
        ProviderError
            If the provider raises an unrecoverable error (e.g. unsupported
            route).
        """
        # Step 1: analyze
        analysis = self._analyzer.analyze(query)

        # Step 2: route
        decision = self._engine.decide(analysis)

        # Step 3: generate — time only the provider call
        t_start = time.perf_counter()
        provider_response: ProviderResponse = self._provider.generate(
            query, decision.selected_route
        )
        t_end = time.perf_counter()

        latency_ms = (t_end - t_start) * 1000.0

        # Step 4: assemble
        return ChatResponse(
            query          = query,
            response       = provider_response.text,
            task_type      = decision.task_type,
            complexity     = decision.complexity,
            selected_route = decision.selected_route,
            model_tier     = decision.model_tier,
            routing_reason = decision.routing_reason,
            provider       = provider_response.provider,
            is_mock        = provider_response.is_mock,
            latency_ms     = round(latency_ms, 3),
        )

    # ------------------------------------------------------------------
    # Health check
    # ------------------------------------------------------------------

    def health_check(self) -> bool:
        """
        Return ``True`` if the provider reports itself healthy.

        The analyzer and routing engine are always healthy (pure in-process
        logic), so only the provider is probed here.
        """
        try:
            return self._provider.health_check()
        except Exception:
            return False
