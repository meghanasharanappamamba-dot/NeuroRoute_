"""
NeuroRoute providers package.

Each provider implements the LLMProvider abstract base class defined in
base.py.  The MockLLMProvider in mock_provider.py is the only concrete
implementation in Phase 4.  Real providers (OpenAI, Anthropic, etc.) will
be added later by creating a new module here and registering it with the
InferenceService in inference.py.
"""
