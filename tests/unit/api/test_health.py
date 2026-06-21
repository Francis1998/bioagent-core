"""Tests for FastAPI /health endpoint."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from fastapi.testclient import TestClient

if TYPE_CHECKING:
    from _pytest.capture import CaptureFixture
    from _pytest.fixtures import FixtureRequest
    from _pytest.logging import LogCaptureFixture
    from _pytest.monkeypatch import MonkeyPatch
    from pytest_mock.plugin import MockerFixture


@pytest.fixture()
def client() -> TestClient:
    """Return a synchronous test client."""
    from bioagent.api.main import app
    with TestClient(app, raise_server_exceptions=True) as c:
        yield c


class TestHealthEndpoint:
    """Tests for GET /health."""

    def test_returns_200(self, client: TestClient) -> None:
        """GET /health must return HTTP 200."""
        assert client.get("/health").status_code == 200

    def test_response_schema(self, client: TestClient) -> None:
        """Response must have status, agent_ready, version, timestamp."""
        data = client.get("/health").json()
        for key in ("status", "agent_ready", "version", "timestamp"):
            assert key in data

    def test_status_ok(self, client: TestClient) -> None:
        """status field must be 'ok'."""
        assert client.get("/health").json()["status"] == "ok"
