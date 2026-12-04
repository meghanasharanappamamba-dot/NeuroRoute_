"""
Mock LLM Provider – NeuroRoute Phase 4.

Returns deterministic, clearly-labelled simulated responses for all three
active routes (QUICK, BALANCED, REASONING).  No network calls are made.

Every response text begins with "[SIMULATED]" so the mock nature is
unambiguous in logs, the UI and any downstream processing.

Design rules
------------
* Responses are keyed on ``Route`` so the mock behaves differently per
  tier, mirroring how a real provider would use different models per route.
* The response texts are intentionally generic — they describe *what* a
  real model *would* do for the query rather than fabricating an answer.
* ``health_check`` always returns ``True``; the mock has no external deps.
* Requesting an unsupported route raises ``ProviderError`` so the
  inference service surfaces the problem clearly.
"""

from backend.providers.base import LLMProvider, ProviderError, ProviderResponse
from backend.schemas import Route

# ---------------------------------------------------------------------------
# Response templates
# ---------------------------------------------------------------------------
# Each template receives the query via ``str.format(query=...)``.
# The [SIMULATED] prefix is mandatory — never remove it.

_TEMPLATES: dict[Route, str] = {
    Route.QUICK: (
        "[SIMULATED – QUICK route / lightweight tier]\n"
        "This is a simulated fast response to: \"{query}\"\n"
        "A real lightweight model would return a concise, direct answer "
        "with minimal elaboration, optimised for low latency."
    ),
    Route.BALANCED: (
        "[SIMULATED – BALANCED route / intermediate tier]\n"
        "This is a simulated balanced response to: \"{query}\"\n"
        "A real intermediate model would return a well-structured answer "
        "with moderate detail, trading some latency for higher quality."
    ),
    Route.REASONING: (
        "[SIMULATED – REASONING route / advanced tier]\n"
        "This is a simulated reasoning response to: \"{query}\"\n"
        "A real advanced model would work through the problem step-by-step, "
        "considering multiple perspectives before arriving at a conclusion."
    ),
}

_PROVIDER_ID = "mock"


class MockLLMProvider(LLMProvider):
    """
    Deterministic mock provider for development and testing.

    Usage::

        provider = MockLLMProvider()
        response = provider.generate("What is RAM?", Route.QUICK)
        # response.is_mock is True
        # response.text starts with "[SIMULATED"
    """

    @property
    def provider_id(self) -> str:
        return _PROVIDER_ID

    def generate(self, query: str, route: Route) -> ProviderResponse:
        """
        Return a pre-scripted simulated response for *query* on *route*.

        Parameters
        ----------
        query:
            The original user query.  Embedded in the response text so the
            caller can confirm the right query was processed.
        route:
            Must be ``QUICK``, ``BALANCED`` or ``REASONING``.  ``CODE`` and
            ``RAG`` routes are reserved for a future phase and will raise
            ``ProviderError`` if requested now.

        Raises
        ------
        ProviderError
            If *route* is not in the supported template map.
        """
        template = _TEMPLATES.get(route)
        if template is None:
            raise ProviderError(
                f"MockLLMProvider does not support route '{route.value}'. "
                f"Supported routes: {[r.value for r in _TEMPLATES]}"
            )

        # Truncate very long queries in the embedded text to keep responses
        # readable, but always use the full query for actual processing.
        display_query = query if len(query) <= 120 else query[:117] + "..."
        text = template.format(query=display_query)

        return ProviderResponse(
            text         = text,
            provider     = _PROVIDER_ID,
            is_mock      = True,
            is_truncated = False,   # fixed templates are never cut off
        )

    def health_check(self) -> bool:
        """Always returns True; the mock has no external dependencies."""
        return True
