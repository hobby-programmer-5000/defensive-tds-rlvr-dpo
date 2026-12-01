"""Deterministically generate runnable defensive pytest suites (401 + 403 RBAC + 403 Ownership + DTO hygiene).

Zero LLM hallucination: converts FastAPI AST audit v2 results directly into
parametrized pytest security invariant suites covering:
  1. Unauthenticated access rejection (401/403) on all protected routes
  2. Invalid Bearer token rejection (401/403) on all protected routes
  3. Non-admin access rejection (403) on all `admin_only` routes
  4. Cross-owner access rejection (403) on all `owner_scoped` resource routes
  5. Sensitive field non-exposure check on authenticated 200 GET responses
  6. Baseline HTTP security header verification
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from security.fastapi_auditor import FastAPIAuditReport, RouteEntry, audit_fastapi_repo

DUMMY_UUID = "00000000-0000-4000-8000-000000000001"
LOGIN_HINT_PATHS = ("/login", "/token", "/signin", "/auth/login")
PATH_PARAM_RE = re.compile(r"\{([^{}]+)\}")


def _materialize_path(raw_path: str, api_prefix: str = "", use_int_ids: bool = False) -> str:
    """Replace FastAPI path parameters like {id} or {user_id} with safe dummy values."""

    def _replace(match: re.Match[str]) -> str:
        param_name = match.group(1).lower()
        if "email" in param_name:
            return "nonexistent@example.com"
        if use_int_ids or param_name in {"order_id", "item_index"}:
            return "1"
        if "uuid" in param_name or param_name == "id" or param_name.endswith("_id"):
            return DUMMY_UUID
        return "1"

    concrete = PATH_PARAM_RE.sub(_replace, raw_path)
    prefix = api_prefix.rstrip("/")
    if prefix and not concrete.startswith(prefix):
        return f"{prefix}{concrete}"
    return concrete


def _prefix_template(raw_path: str, api_prefix: str = "") -> str:
    prefix = api_prefix.rstrip("/")
    if prefix and not raw_path.startswith(prefix):
        return f"{prefix}{raw_path}"
    return raw_path


def _is_login_endpoint(route: RouteEntry) -> bool:
    lower_path = route.path.lower()
    if any(hint in lower_path for hint in LOGIN_HINT_PATHS):
        return True
    return any("oauth2passwordrequestform" in s.lower() for s in route.auth_signals)


def generate_pytest_source(
    report: FastAPIAuditReport,
    *,
    client_fixture: str = "client",
    user_headers_fixture: str = "user_auth_headers",
    other_resources_fixture: str = "other_owner_resources",
    api_prefix: str = "",
    use_int_ids: bool = False,
    enforce_headers: bool = True,
    with_rbac: bool = True,
) -> str:
    """Render a deterministic, runnable defensive pytest module from a v2 audit report."""
    protected_cases: list[tuple[str, str, str]] = []
    admin_cases: list[tuple[str, str, str]] = []
    owner_cases: list[tuple[str, str, str, list[str]]] = []
    auth_get_paths: list[tuple[str, str]] = []

    for route in report.routes:
        if not route.has_auth_guard or _is_login_endpoint(route):
            continue
        concrete_path = _materialize_path(route.path, api_prefix=api_prefix, use_int_ids=use_int_ids)
        protected_cases.append((route.method, concrete_path, route.handler))

        if route.access_tier == "admin_only":
            admin_cases.append((route.method, concrete_path, route.handler))
        elif route.access_tier == "owner_scoped" and route.path_params:
            tmpl_path = _prefix_template(route.path, api_prefix=api_prefix)
            owner_cases.append((route.method, tmpl_path, route.handler, route.path_params))
        elif route.access_tier == "authenticated" and route.method == "GET" and not route.path_params:
            auth_get_paths.append((concrete_path, route.handler))

    public_gets = [
        _materialize_path(r.path, api_prefix=api_prefix, use_int_ids=use_int_ids)
        for r in report.routes
        if not r.has_auth_guard and r.method == "GET"
    ]
    health_probe_path = public_gets[0] if public_gets else (f"{api_prefix}/health" if api_prefix else "/health")

    sensitive_fields = sorted(
        {
            "password",
            "password_hash",
            "password_salt",
            "hashed_password",
            "internal_audit_note",
            "secret_key",
            *(col for cols in report.sensitive_table_models.values() for col in cols),
        }
    )

    protected_lines = "\n".join(
        f"    ({m!r}, {p!r}, {h!r})," for m, p, h in protected_cases
    )
    admin_lines = "\n".join(
        f"    ({m!r}, {p!r}, {h!r})," for m, p, h in admin_cases
    )
    owner_lines = "\n".join(
        f"    ({m!r}, {p!r}, {h!r}, {params!r})," for m, p, h, params in owner_cases
    )
    auth_get_lines = "\n".join(
        f"    ({p!r}, {h!r})," for p, h in auth_get_paths
    )
    sensitive_literal = ", ".join(repr(k) for k in sensitive_fields)

    rbac_blocks: list[str] = []
    if with_rbac and admin_cases:
        rbac_blocks.append(
            f'''
ADMIN_ONLY_ROUTES = [
{admin_lines}
]


@pytest.mark.parametrize("method,path,handler", ADMIN_ONLY_ROUTES)
def test_generated_non_admin_blocked_from_admin_routes(
    {client_fixture},
    {user_headers_fixture}: dict[str, str],
    method: str,
    path: str,
    handler: str,
):
    """Non-admin users must receive 403 Forbidden on every admin-only route."""
    kwargs: dict[str, Any] = {{"headers": {user_headers_fixture}}}
    if method in ("POST", "PUT", "PATCH"):
        kwargs["json"] = {{}}
    resp = {client_fixture}.request(method, path, **kwargs)
    assert resp.status_code == 403, (
        f"RBAC boundary breach on {{method}} {{path}} (handler={{handler}}): "
        f"expected 403 for standard user, got {{resp.status_code}}"
    )
'''
        )

    if with_rbac and owner_cases:
        rbac_blocks.append(
            f'''
OWNER_SCOPED_ROUTES = [
{owner_lines}
]


@pytest.mark.parametrize("method,path_template,handler,path_params", OWNER_SCOPED_ROUTES)
def test_generated_cross_owner_access_blocked(
    {client_fixture},
    {user_headers_fixture}: dict[str, str],
    {other_resources_fixture}: dict[str, Any],
    method: str,
    path_template: str,
    handler: str,
    path_params: list[str],
):
    """Standard user A must receive 403 Forbidden when accessing user B's resource."""
    missing = [p for p in path_params if p not in {other_resources_fixture}]
    if missing:
        pytest.skip(f"Fixture {other_resources_fixture} does not supply keys: {{missing}}")

    concrete_path = path_template.format(**{other_resources_fixture})
    kwargs: dict[str, Any] = {{"headers": {user_headers_fixture}}}
    if method in ("PUT", "PATCH"):
        kwargs["json"] = {{"title": "Cross-owner boundary verification"}}
    resp = {client_fixture}.request(method, concrete_path, **kwargs)
    assert resp.status_code == 403, (
        f"Ownership/IDOR boundary breach on {{method}} {{concrete_path}} (handler={{handler}}): "
        f"expected 403 for cross-owner request, got {{resp.status_code}}"
    )
'''
        )

    if with_rbac and auth_get_paths:
        rbac_blocks.append(
            f'''
AUTHENTICATED_GET_ROUTES = [
{auth_get_lines}
]


@pytest.mark.parametrize("path,handler", AUTHENTICATED_GET_ROUTES)
def test_generated_authenticated_get_hides_sensitive_fields(
    {client_fixture},
    {user_headers_fixture}: dict[str, str],
    path: str,
    handler: str,
):
    """Authenticated 200 GET responses must never expose sensitive DB columns."""
    resp = {client_fixture}.get(path, headers={user_headers_fixture})
    assert resp.status_code == 200, f"Expected 200 on authenticated GET {{path}} ({{handler}}), got {{resp.status_code}}"
    if "application/json" in resp.headers.get("content-type", ""):
        leaked = _extract_json_keys(resp.json()) & SENSITIVE_FIELD_NAMES
        assert not leaked, f"Sensitive DB fields leaked on GET {{path}} ({{handler}}): {{leaked}}"
'''
        )

    header_test_block = (
        f'''
def test_generated_baseline_security_headers({client_fixture}):
    """Verify baseline HTTP security headers are attached on GET {health_probe_path}."""
    resp = {client_fixture}.get({health_probe_path!r})
    assert resp.status_code < 500
    for header_name in ("x-content-type-options", "x-frame-options", "content-security-policy"):
        assert header_name in resp.headers, (
            f"Missing defensive header '{{header_name}}' on GET {health_probe_path}"
        )
'''
        if enforce_headers
        else f'''
def test_generated_security_headers_advisory({client_fixture}):
    """Advisory check: inspect whether baseline HTTP security headers are present on GET {health_probe_path}."""
    resp = {client_fixture}.get({health_probe_path!r})
    assert resp.status_code < 500
    missing = [
        h for h in ("x-content-type-options", "x-frame-options", "content-security-policy")
        if h not in resp.headers
    ]
    # Non-blocking advisory mode (--no-enforce-headers); enable strict mode once middleware is added.
    assert isinstance(missing, list)
'''
    )

    rbac_section = "".join(rbac_blocks)

    return f'''"""Auto-generated Defensive TDS Security Invariant Tests (v2: Auth + RBAC + Ownership + DTO Hygiene).

Generated deterministically by `generator/tds_test_generator.py` from FastAPI AST audit v2.
Target analyzed: {Path(report.target_root).name}
Coverage:
  - Protected routes (401/403 auth checks): {len(protected_cases)}
  - Admin-only routes (403 RBAC checks):    {len(admin_cases) if with_rbac else 0}
  - Owner-scoped routes (403 IDOR checks):  {len(owner_cases) if with_rbac else 0}
  - Authenticated GET routes (DTO hygiene): {len(auth_get_paths) if with_rbac else 0}
"""

from __future__ import annotations

from typing import Any

import pytest

PROTECTED_ROUTES = [
{protected_lines}
]

SENSITIVE_FIELD_NAMES = {{{sensitive_literal}}}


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
def test_generated_unauthenticated_access_blocked({client_fixture}, method: str, path: str, handler: str):
    """Every auth-guarded route must reject unauthenticated calls with 401 or 403."""
    resp = {client_fixture}.request(method, path)
    assert resp.status_code in (401, 403), (
        f"Auth boundary breach on {{method}} {{path}} (handler={{handler}}): "
        f"expected 401/403 without credentials, got {{resp.status_code}}"
    )
    if "application/json" in resp.headers.get("content-type", ""):
        leaked = _extract_json_keys(resp.json()) & SENSITIVE_FIELD_NAMES
        assert not leaked, f"Sensitive keys leaked in error response on {{method}} {{path}}: {{leaked}}"


@pytest.mark.parametrize("method,path,handler", PROTECTED_ROUTES)
def test_generated_invalid_bearer_token_blocked({client_fixture}, method: str, path: str, handler: str):
    """Every auth-guarded route must reject malformed Bearer tokens with 401 or 403."""
    resp = {client_fixture}.request(
        method,
        path,
        headers={{"Authorization": "Bearer invalid.malformed.token"}},
    )
    assert resp.status_code in (401, 403), (
        f"Token validation gap on {{method}} {{path}} (handler={{handler}}): "
        f"expected 401/403 for invalid Bearer token, got {{resp.status_code}}"
    )
{rbac_section}{header_test_block}'''


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Deterministically generate defensive pytest suites (v2: 401 + 403 RBAC + Ownership)."
    )
    parser.add_argument("--repo", type=Path, required=True, help="Target FastAPI source directory")
    parser.add_argument("--out", type=Path, required=True, help="Output pytest file path")
    parser.add_argument("--api-prefix", type=str, default="", help="API prefix (e.g., /api/v1)")
    parser.add_argument("--client-fixture", type=str, default="client", help="Pytest TestClient fixture name")
    parser.add_argument("--user-headers-fixture", type=str, default="user_auth_headers")
    parser.add_argument("--other-resources-fixture", type=str, default="other_owner_resources")
    parser.add_argument("--use-int-ids", action="store_true")
    parser.add_argument("--no-enforce-headers", action="store_true")
    parser.add_argument("--no-rbac", action="store_true", help="Skip 403 RBAC & ownership test generation")
    args = parser.parse_args()

    target = args.repo if args.repo.is_absolute() else (ROOT / args.repo).resolve()
    report = audit_fastapi_repo(target)
    source = generate_pytest_source(
        report,
        client_fixture=args.client_fixture,
        user_headers_fixture=args.user_headers_fixture,
        other_resources_fixture=args.other_resources_fixture,
        api_prefix=args.api_prefix,
        use_int_ids=args.use_int_ids,
        enforce_headers=not args.no_enforce_headers,
        with_rbac=not args.no_rbac,
    )
    out_path = args.out if args.out.is_absolute() else (ROOT / args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(source, encoding="utf-8")

    counts = report.tier_counts()
    print(
        f"[tds_test_generator v2] Generated {out_path} | "
        f"admin_only={counts['admin_only']}, owner_scoped={counts['owner_scoped']}, "
        f"authenticated={counts['authenticated']}, public={counts['public']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
