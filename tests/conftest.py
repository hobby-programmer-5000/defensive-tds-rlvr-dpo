"""Shared pytest fixtures spinning up a fresh cloned & synthetically seeded sandbox DB."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.db import init_schema
from app.main import app
from sandbox.clone_schema import clone_schema_only
from sandbox.seed_synthetic import seed_sandbox_db


@pytest.fixture()
def sandbox_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """Create a simulated source DB, clone schema-only into sandbox DB, and seed synthetic rows."""
    source_db = tmp_path / "simulated_source.db"
    sandbox_db = tmp_path / "sandbox.db"

    init_schema(source_db)
    clone_schema_only(source_db, sandbox_db)
    seed_sandbox_db(sandbox_db)

    monkeypatch.setenv("TDS_DB_PATH", str(sandbox_db))
    monkeypatch.setenv("TDS_TOKEN_SECRET", "pytest-ephemeral-signing-secret")
    return {"source_db": source_db, "sandbox_db": sandbox_db}


@pytest.fixture()
def client(sandbox_env: dict[str, Path]) -> TestClient:
    with TestClient(app) as test_client:
        yield test_client


def auth_header(client: TestClient, username: str, password: str) -> dict[str, str]:
    resp = client.post("/auth/login", json={"username": username, "password": password})
    assert resp.status_code == 200, resp.text
    token = resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture()
def user_auth_headers(client: TestClient) -> dict[str, str]:
    """Standard non-admin synthetic user Authorization header for auto-generated RBAC tests."""
    return auth_header(client, "alice_synth", "AliceSynth!2026")


@pytest.fixture()
def other_owner_resources(client: TestClient) -> dict[str, int]:
    """Map of path parameter names -> synthetic resource IDs owned by another user (bob_synth)."""
    bob_headers = auth_header(client, "bob_synth", "BobSynth!2026")
    bob_orders = client.get("/orders", headers=bob_headers).json()
    return {"order_id": int(bob_orders[0]["id"])}
