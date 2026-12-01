"""Auto-generated Defensive TDS Security Invariant Tests (v2: Auth + RBAC + Ownership + DTO Hygiene).

Generated deterministically by `generator/tds_test_generator.py` from FastAPI AST audit v2.
Target analyzed: app
Coverage:
  - Protected routes (401/403 auth checks): 5
  - Admin-only routes (403 RBAC checks):    1
  - Owner-scoped routes (403 IDOR checks):  1
  - Authenticated GET routes (DTO hygiene): 2
"""

from __future__ import annotations

from typing import Any

import pytest

PROTECTED_ROUTES = [
    ('GET', '/users/me', 'read_me'),
    ('GET', '/orders', 'list_my_orders'),
    ('POST', '/orders', 'create_order'),
    ('GET', '/orders/1', 'get_order'),
    ('GET', '/admin/summary', 'admin_summary'),
]

SENSITIVE_FIELD_NAMES = {'hashed_password', 'internal_audit_note', 'password', 'password_hash', 'password_salt', 'secret_key'}


def _extract_json_keys(payload: Any) -> set[str]:
    keys: set[str] = set()
    if isinstance(payload, dict):
        for k, v in payload.items():
            keys.add(str(k).lower())
            keys.update(_extract_json_keys(v))
    elif isinstance(payload, list):
        for item in payload:
            keys.update(_extract_json_keys(item))
    return keys


@pytest.mark.parametrize("method,path,handler", PROTECTED_ROUTES)
def test_generated_unauthenticated_access_blocked(client, method: str, path: str, handler: str):
    """Every auth-guarded route must reject unauthenticated calls with 401 or 403."""
    resp = client.request(method, path)
    assert resp.status_code in (401, 403), (
        f"Auth boundary breach on {method} {path} (handler={handler}): "
        f"expected 401/403 without credentials, got {resp.status_code}"
    )
    if "application/json" in resp.headers.get("content-type", ""):
        leaked = _extract_json_keys(resp.json()) & SENSITIVE_FIELD_NAMES
        assert not leaked, f"Sensitive keys leaked in error response on {method} {path}: {leaked}"


@pytest.mark.parametrize("method,path,handler", PROTECTED_ROUTES)
def test_generated_invalid_bearer_token_blocked(client, method: str, path: str, handler: str):
    """Every auth-guarded route must reject malformed Bearer tokens with 401 or 403."""
    resp = client.request(
        method,
        path,
        headers={"Authorization": "Bearer invalid.malformed.token"},
    )
    assert resp.status_code in (401, 403), (
        f"Token validation gap on {method} {path} (handler={handler}): "
        f"expected 401/403 for invalid Bearer token, got {resp.status_code}"
    )

ADMIN_ONLY_ROUTES = [
    ('GET', '/admin/summary', 'admin_summary'),
]


@pytest.mark.parametrize("method,path,handler", ADMIN_ONLY_ROUTES)
def test_generated_non_admin_blocked_from_admin_routes(
    client,
    user_auth_headers: dict[str, str],
    method: str,
    path: str,
    handler: str,
):
    """Non-admin users must receive 403 Forbidden on every admin-only route."""
    kwargs: dict[str, Any] = {"headers": user_auth_headers}
    if method in ("POST", "PUT", "PATCH"):
        kwargs["json"] = {}
    resp = client.request(method, path, **kwargs)
    assert resp.status_code == 403, (
        f"RBAC boundary breach on {method} {path} (handler={handler}): "
        f"expected 403 for standard user, got {resp.status_code}"
    )

OWNER_SCOPED_ROUTES = [
    ('GET', '/orders/{order_id}', 'get_order', ['order_id']),
]


@pytest.mark.parametrize("method,path_template,handler,path_params", OWNER_SCOPED_ROUTES)
def test_generated_cross_owner_access_blocked(
    client,
    user_auth_headers: dict[str, str],
    other_owner_resources: dict[str, Any],
    method: str,
    path_template: str,
    handler: str,
    path_params: list[str],
):
    """Standard user A must receive 403 Forbidden when accessing user B's resource."""
    missing = [p for p in path_params if p not in other_owner_resources]
    if missing:
        pytest.skip(f"Fixture other_owner_resources does not supply keys: {missing}")

    concrete_path = path_template.format(**other_owner_resources)
    kwargs: dict[str, Any] = {"headers": user_auth_headers}
    if method in ("PUT", "PATCH"):
        kwargs["json"] = {"title": "Cross-owner boundary verification"}
    resp = client.request(method, concrete_path, **kwargs)
    assert resp.status_code == 403, (
        f"Ownership/IDOR boundary breach on {method} {concrete_path} (handler={handler}): "
        f"expected 403 for cross-owner request, got {resp.status_code}"
    )

AUTHENTICATED_GET_ROUTES = [
    ('/users/me', 'read_me'),
    ('/orders', 'list_my_orders'),
]


@pytest.mark.parametrize("path,handler", AUTHENTICATED_GET_ROUTES)
def test_generated_authenticated_get_hides_sensitive_fields(
    client,
    user_auth_headers: dict[str, str],
    path: str,
    handler: str,
):
    """Authenticated 200 GET responses must never expose sensitive DB columns."""
    resp = client.get(path, headers=user_auth_headers)
    assert resp.status_code == 200, f"Expected 200 on authenticated GET {path} ({handler}), got {resp.status_code}"
    if "application/json" in resp.headers.get("content-type", ""):
        leaked = _extract_json_keys(resp.json()) & SENSITIVE_FIELD_NAMES
        assert not leaked, f"Sensitive DB fields leaked on GET {path} ({handler}): {leaked}"

def test_generated_baseline_security_headers(client):
    """Verify baseline HTTP security headers are attached on GET /health."""
    resp = client.get('/health')
    assert resp.status_code < 500
    for header_name in ("x-content-type-options", "x-frame-options", "content-security-policy"):
        assert header_name in resp.headers, (
            f"Missing defensive header '{header_name}' on GET /health"
        )
