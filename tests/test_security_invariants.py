"""Defensive TDS tests verifying authentication, authorization, DTO hygiene, headers, and input handling."""

from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient

from app.auth import create_access_token
from tests.conftest import auth_header

FORBIDDEN_RESPONSE_KEYS = {"password", "password_hash", "password_salt", "internal_audit_note"}
REQUIRED_SECURITY_HEADERS = {
    "x-content-type-options": "nosniff",
    "x-frame-options": "DENY",
    "content-security-policy": "default-src 'none'; frame-ancestors 'none'",
    "cache-control": "no-store",
}


def _collect_keys(obj: Any) -> set[str]:
    keys: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.add(str(k))
            keys.update(_collect_keys(v))
    elif isinstance(obj, list):
        for item in obj:
            keys.update(_collect_keys(item))
    return keys


# 1. Authentication boundary invariants
def test_protected_routes_reject_missing_token(client: TestClient) -> None:
    for path in ("/users/me", "/orders", "/orders/1", "/admin/summary"):
        resp = client.get(path)
        assert resp.status_code == 401, f"Expected 401 for unauthenticated GET {path}"


def test_protected_route_rejects_tampered_and_expired_tokens(client: TestClient) -> None:
    valid_token = create_access_token(user_id=1, username="alice_synth", role="user", ttl_seconds=600)
    payload_part, sig_part = valid_token.split(".", 1)
    flipped_char = "A" if sig_part[0] != "A" else "B"
    tampered = f"{payload_part}.{flipped_char}{sig_part[1:]}"

    resp_tampered = client.get("/users/me", headers={"Authorization": f"Bearer {tampered}"})
    assert resp_tampered.status_code == 401

    expired = create_access_token(user_id=1, username="alice_synth", role="user", ttl_seconds=-10)
    resp_expired = client.get("/users/me", headers={"Authorization": f"Bearer {expired}"})
    assert resp_expired.status_code == 401


def test_login_rejects_wrong_password(client: TestClient) -> None:
    resp = client.post(
        "/auth/login",
        json={"username": "alice_synth", "password": "WrongPassword!"},
    )
    assert resp.status_code == 401


# 2. Authorization & resource ownership invariants
def test_user_cannot_read_another_users_order(client: TestClient) -> None:
    alice_headers = auth_header(client, "alice_synth", "AliceSynth!2026")
    bob_headers = auth_header(client, "bob_synth", "BobSynth!2026")

    bob_orders = client.get("/orders", headers=bob_headers).json()
    assert len(bob_orders) >= 1
    bob_order_id = bob_orders[0]["id"]

    # Alice attempting to access Bob's order must receive 403 Forbidden
    resp = client.get(f"/orders/{bob_order_id}", headers=alice_headers)
    assert resp.status_code == 403


def test_admin_endpoint_enforces_role_boundary(client: TestClient) -> None:
    alice_headers = auth_header(client, "alice_synth", "AliceSynth!2026")
    admin_headers = auth_header(client, "admin_synth", "AdminSynth!2026")

    resp_user = client.get("/admin/summary", headers=alice_headers)
    assert resp_user.status_code == 403

    resp_admin = client.get("/admin/summary", headers=admin_headers)
    assert resp_admin.status_code == 200
    assert resp_admin.json() == {"total_users": 3, "total_orders": 3}


# 3. Response DTO hygiene & strict input schema (prevent mass-assignment / data exposure)
def test_responses_never_expose_sensitive_internal_fields(client: TestClient) -> None:
    alice_headers = auth_header(client, "alice_synth", "AliceSynth!2026")

    for path in ("/users/me", "/orders"):
        resp = client.get(path, headers=alice_headers)
        assert resp.status_code == 200
        body = resp.json()
        leaked = _collect_keys(body) & FORBIDDEN_RESPONSE_KEYS
        assert not leaked, f"Sensitive keys leaked in {path}: {leaked}"
        assert "synthetic-audit" not in resp.text
        assert "synthetic-order-note" not in resp.text


def test_order_creation_rejects_unexpected_extra_fields(client: TestClient) -> None:
    alice_headers = auth_header(client, "alice_synth", "AliceSynth!2026")
    resp = client.post(
        "/orders",
        headers=alice_headers,
        json={
            "item_name": "Desk Lamp",
            "amount_cents": 2500,
            "owner_id": 999,  # Unexpected field must be rejected by extra='forbid'
        },
    )
    assert resp.status_code == 422


# 4. Security response headers invariant
def test_baseline_security_headers_are_present(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    for header_name, expected_value in REQUIRED_SECURITY_HEADERS.items():
        assert resp.headers.get(header_name) == expected_value


# 5. Parameterized query & special-character literal handling invariant
def test_order_search_handles_special_characters_safely_as_literals(client: TestClient) -> None:
    alice_headers = auth_header(client, "alice_synth", "AliceSynth!2026")

    # Create an order containing quotes and wildcard characters to verify literal matching
    special_name = "50% Off 'Special'_Item; (v1)"
    create_resp = client.post(
        "/orders",
        headers=alice_headers,
        json={"item_name": special_name, "amount_cents": 1500},
    )
    assert create_resp.status_code == 201

    # Querying with wildcard characters must match literally without leaking unrelated rows
    search_resp = client.get("/orders", headers=alice_headers, params={"q": "50% Off 'Special'"})
    assert search_resp.status_code == 200
    items = search_resp.json()
    assert len(items) == 1
    assert items[0]["item_name"] == special_name
