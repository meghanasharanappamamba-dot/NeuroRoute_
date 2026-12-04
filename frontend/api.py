"""
NeuroRoute API client – Phase 6.

A thin, dependency-free HTTP client for the FastAPI backend.  Kept separate
from the Streamlit UI so it can be unit-tested with mocked ``requests``
responses without touching Streamlit or the network.

Design rules
------------
* The only server this client ever talks to is the FastAPI backend
  (configurable via ``NEUROROUTE_BACKEND_URL`` or the constructor).
* No API keys, no credentials, no direct Groq access — the frontend never
  sees provider credentials.
* Every method returns a plain dict on success, or raises one of the typed
  exceptions below on failure.  The UI catches these and renders a friendly
  message.
* Timeouts are always set — a hung request must never freeze the dashboard.
"""

import os
from typing import Any, Optional

import requests

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class BackendError(Exception):
    """Base class for all backend-communication failures."""


class BackendUnavailableError(BackendError):
    """The backend could not be reached (connection refused, DNS failure)."""


class BackendTimeoutError(BackendError):
    """The backend did not respond within the configured timeout."""


class BackendRateLimitError(BackendError):
    """The backend (or its provider) reported a rate limit (HTTP 429/502)."""


class BackendRequestError(BackendError):
    """The backend rejected the request (HTTP 4xx other than 429)."""


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

DEFAULT_BACKEND_URL = "http://127.0.0.1:8000"
_DEFAULT_TIMEOUT = 30  # seconds


class NeuroRouteClient:
    """
    HTTP client for the NeuroRoute FastAPI backend.

    Usage::

        client = NeuroRouteClient()                     # default URL
        health = client.health()                        # GET /health
        result = client.chat("What is RAM?")            # POST /chat
    """

    def __init__(self, base_url: Optional[str] = None, timeout: int = _DEFAULT_TIMEOUT):
        """
        Parameters
        ----------
        base_url:
            Backend root URL.  Falls back to the ``NEUROROUTE_BACKEND_URL``
            environment variable, then to ``http://127.0.0.1:8000``.
        timeout:
            Per-request timeout in seconds.
        """
        self._base_url = (
            base_url
            or os.environ.get("NEUROROUTE_BACKEND_URL")
            or DEFAULT_BACKEND_URL
        ).rstrip("/")
        self._timeout = timeout

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def base_url(self) -> str:
        return self._base_url

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _request(self, method: str, path: str, json_body: Optional[dict] = None) -> Any:
        """
        Perform an HTTP request and translate failures to typed exceptions.

        Returns the parsed JSON body on 2xx.
        """
        url = f"{self._base_url}{path}"
        try:
            resp = requests.request(method, url, json=json_body, timeout=self._timeout)
        except requests.exceptions.ConnectionError as exc:
            raise BackendUnavailableError(
                f"Cannot reach the NeuroRoute backend at {self._base_url}. "
                "Is the server running?"
            ) from exc
        except requests.exceptions.Timeout as exc:
            raise BackendTimeoutError(
                f"The backend did not respond within {self._timeout}s."
            ) from exc
        except requests.exceptions.RequestException as exc:
            raise BackendError(f"Request to backend failed: {type(exc).__name__}") from exc

        if resp.status_code == 429:
            raise BackendRateLimitError("The backend reported a rate limit. Try again shortly.")
        if resp.status_code == 502:
            # Provider-level failure surfaced by the backend
            detail = resp.json().get("detail", "provider failure") if resp.text else ""
            raise BackendRateLimitError(
                f"The inference provider failed: {detail}"
            )
        if 400 <= resp.status_code < 500:
            detail = ""
            try:
                detail = resp.json().get("detail", "")
            except ValueError:
                pass
            raise BackendRequestError(
                f"The backend rejected the request (HTTP {resp.status_code}). {detail}".strip()
            )
        if resp.status_code >= 500:
            raise BackendError(
                f"The backend reported an internal error (HTTP {resp.status_code})."
            )

        return resp.json()

    # ------------------------------------------------------------------
    # Endpoints
    # ------------------------------------------------------------------

    def health(self) -> dict:
        """GET /health — backend status, version, component map."""
        return self._request("GET", "/health")

    def analyze(self, query: str) -> dict:
        """POST /analyze — task type, complexity, features."""
        return self._request("POST", "/analyze", json_body={"query": query})

    def route(self, query: str) -> dict:
        """POST /route — routing decision without inference."""
        return self._request("POST", "/route", json_body={"query": query})

    def chat(self, query: str) -> dict:
        """POST /chat — full inference with routing metadata and metrics."""
        return self._request("POST", "/chat", json_body={"query": query})
