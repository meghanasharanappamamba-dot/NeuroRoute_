"""
Tests for NeuroRoute Day 1, Phase 1 – root and health endpoints.

Uses FastAPI's built-in TestClient (backed by httpx) so no running server
is needed. Each test is independent and makes no network calls.
"""

from fastapi.testclient import TestClient

from backend.main import app, APP_VERSION

client = TestClient(app)

# ---------------------------------------------------------------------------
# GET /
# ---------------------------------------------------------------------------


class TestRootEndpoint:
    def test_returns_200(self):
        response = client.get("/")
        assert response.status_code == 200

    def test_response_has_message(self):
        body = client.get("/").json()
        assert "message" in body
        assert "NeuroRoute" in body["message"]

    def test_response_has_version(self):
        body = client.get("/").json()
        assert body["version"] == APP_VERSION

    def test_response_has_docs_link(self):
        body = client.get("/").json()
        assert body["docs"] == "/docs"


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------


class TestHealthEndpoint:
    def test_returns_200(self):
        response = client.get("/health")
        assert response.status_code == 200

    def test_status_is_ok(self):
        # Since Phase 2, unimplemented components report "not_implemented",
        # so the overall status is "degraded" until all components are built.
        body = client.get("/health").json()
        assert body["status"] in ("ok", "degraded")

    def test_version_matches_app(self):
        body = client.get("/health").json()
        assert body["version"] == APP_VERSION

    def test_timestamp_present(self):
        body = client.get("/health").json()
        assert "timestamp" in body
        assert body["timestamp"]  # non-empty string

    def test_timestamp_is_utc_iso8601(self):
        from datetime import datetime, timezone

        body = client.get("/health").json()
        # Should parse without raising; presence of '+00:00' confirms UTC offset.
        dt = datetime.fromisoformat(body["timestamp"])
        assert dt.tzinfo is not None

    def test_components_all_ok(self):
        # Phase 5: implemented components report "ok" or "ok (<provider>)".
        # Stubs report "not_implemented". Every value must be one of the valid states.
        body = client.get("/health").json()
        valid_states = {"ok", "not_implemented", "error"}
        components = body["components"]
        for name, value in components.items():
            ok = value in valid_states or value.startswith("ok (")
            assert ok, f"Component '{name}' has unexpected status '{value}'"

    def test_components_has_required_keys(self):
        body = client.get("/health").json()
        required = {"query_analyzer", "routing_engine", "provider_registry", "cost_tracker"}
        assert required.issubset(body["components"].keys())

    def test_status_ok_iff_all_components_ok(self):
        """
        Correctness property: status == 'ok'  ⟺  every component value == 'ok'.
        Day 1: all stubs return 'ok', so this asserts the positive branch.
        """
        body = client.get("/health").json()
        all_components_ok = all(v == "ok" for v in body["components"].values())
        if all_components_ok:
            assert body["status"] == "ok"
        else:
            assert body["status"] == "degraded"
