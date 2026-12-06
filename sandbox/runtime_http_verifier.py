"""Stack-Agnostic Defensive HTTP / OpenAPI Runtime Contract Verifier (`tds verify-http`).

Verifies ANY running backend service (Go, Spring Boot, Express, NestJS, Next.js, Django,
Flask, ASP.NET Core, Rails, Laravel, Rust, FastAPI) purely over HTTP without language lock-in.

Strictly defensive (0 exploit payloads):
  - Loopback/sandbox guard by default (`--allow-remote` required for non-loopback hosts)
  - TDS-HTTP-001 (HIGH)  : Protected route allows unauthenticated access (expected 401/403)
  - TDS-HTTP-002 (HIGH)  : Protected route accepts invalid Bearer token (expected 401/403)
  - TDS-HTTP-003 (HIGH)  : Admin route allows non-admin user token (expected 403)
  - TDS-HTTP-004 (HIGH)  : Cross-owner resource allows non-owner user token (expected 403/404)
  - TDS-HTTP-005 (MEDIUM): Missing baseline HTTP security headers (nosniff / X-Frame-Options / CSP)
  - TDS-HTTP-006 (HIGH)  : 2xx JSON response leaks sensitive internal credential fields
  - TDS-HTTP-007 (HIGH)  : CORS reflects untrusted origin alongside Access-Control-Allow-Credentials: true
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1", "testserver", "host.docker.internal"}
PARAM_RE = re.compile(r"(?:\{([^{}]+)\}|:([A-Za-z0-9_]+)|<[^>]+>)")
SENSITIVE_JSON_KEYS = {
    "password",
    "password_hash",
    "password_salt",
    "hashed_password",
    "passwordhash",
    "secret_key",
    "secretkey",
    "private_key",
    "privatekey",
    "internal_audit_note",
}
LOGIN_HINTS = ("/login", "/token", "/signin", "/auth/login", "/health", "/ready", "/metrics")
UNTRUSTED_CHECK_ORIGIN = "https://untrusted.defensive-check.invalid"


@dataclass(frozen=True)
class ContractRoute:
    method: str
    path: str
    tier: str = "protected"  # public | protected | admin_only | owner_scoped


@dataclass(frozen=True)
class RuntimeFinding:
    rule_id: str
    severity: str
    file: str
    line: int
    message: str


@dataclass
class RuntimeVerificationReport:
    base_url: str
    verified_at_utc: str
    routes_checked: int
    checks_executed: int
    checks_passed: int
    findings: list[RuntimeFinding] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not any(f.severity == "HIGH" for f in self.findings)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.base_url,
            "verified_at_utc": self.verified_at_utc,
            "passed": self.passed,
            "routes_checked": self.routes_checked,
            "checks_executed": self.checks_executed,
            "checks_passed": self.checks_passed,
            "runtime_http_findings": [asdict(f) for f in self.findings],
            "findings": [asdict(f) for f in self.findings],
        }


def _materialize_path(raw_path: str) -> str:
    concrete = PARAM_RE.sub("1", raw_path)
    return concrete if concrete.startswith("/") else f"/{concrete}"


def _enforce_sandbox_host(base_url: str, allow_remote: bool) -> None:
    parsed = urlparse(base_url)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError(f"Unsupported URL scheme in '{base_url}'. Expected http:// or https://.")
    host = (parsed.hostname or "").lower()
    if not allow_remote and host not in LOOPBACK_HOSTS:
        raise ValueError(
            f"Refusing to probe non-loopback host '{host}' without explicit --allow-remote flag. "
            "Defensive TDS runtime verification targets local/sandbox servers by default."
        )


def _find_sensitive_keys(payload: Any) -> list[str]:
    found: list[str] = []
    if isinstance(payload, dict):
        for k, v in payload.items():
            if str(k).lower() in SENSITIVE_JSON_KEYS:
                found.append(str(k))
            found.extend(_find_sensitive_keys(v))
    elif isinstance(payload, list):
        for item in payload[:25]:
            found.extend(_find_sensitive_keys(item))
    return sorted(set(found))


def load_routes_from_openapi(spec: dict[str, Any]) -> list[ContractRoute]:
    """Extract defensive contract routes from any OpenAPI 3.x or Swagger 2.0 JSON document."""
    routes: list[ContractRoute] = []
    global_security = bool(spec.get("security"))
    for raw_path, methods in (spec.get("paths") or {}).items():
        if not isinstance(methods, dict):
            continue
        for method_key, op in methods.items():
            method = method_key.upper()
            if method not in {"GET", "POST", "PUT", "PATCH", "DELETE"} or not isinstance(op, dict):
                continue
            op_sec = op.get("security")
            is_protected = (bool(op_sec) if op_sec is not None else global_security)
            lower_p = raw_path.lower()
            is_public_probe = (
                "/admin" not in lower_p
                and (
                    lower_p.endswith(("/login", "/token", "/signin", "/auth/login", "/health", "/ready"))
                    or lower_p == "/metrics"
                )
            )
            if not is_protected or is_public_probe:
                tier = "public"
            elif "/admin" in lower_p:
                tier = "admin_only"
            elif PARAM_RE.search(raw_path):
                tier = "owner_scoped"
            else:
                tier = "protected"
            routes.append(ContractRoute(method=method, path=_materialize_path(raw_path), tier=tier))
    return routes


def load_routes_from_audit_json(audit_data: dict[str, Any]) -> list[ContractRoute]:
    """Convert any FastAPI v2 or multi-stack audit JSON into HTTP contract routes."""
    routes: list[ContractRoute] = []
    fp = audit_data.get("fastapi_policy_audit")
    if isinstance(fp, dict):
        for key, tier in (
            ("admin_only_routes", "admin_only"),
            ("owner_scoped_routes", "owner_scoped"),
            ("authenticated_routes", "protected"),
            ("public_routes", "public"),
        ):
            for r in fp.get(key) or []:
                routes.append(
                    ContractRoute(
                        method=str(r.get("method", "GET")).upper(),
                        path=_materialize_path(str(r.get("path", "/"))),
                        tier=tier,
                    )
                )
        return routes

    for r in audit_data.get("routes") or []:
        method = str(r.get("method", "GET")).upper()
        if method == "ANY":
            method = "GET"
        path = _materialize_path(str(r.get("path", "/")))
        has_auth = bool(r.get("has_auth_guard"))
        if not has_auth:
            tier = "public"
        elif "/admin" in path.lower():
            tier = "admin_only"
        else:
            tier = "protected"
        routes.append(ContractRoute(method=method, path=path, tier=tier))
    return routes


def parse_cli_route_spec(spec: str) -> ContractRoute:
    """Parse 'METHOD:/path[:tier]' route specification."""
    parts = spec.split(":")
    if len(parts) < 2:
        raise ValueError(f"Invalid --route '{spec}'. Expected 'METHOD:/path' or 'METHOD:/path:tier'.")
    method = parts[0].strip().upper()
    path = _materialize_path(parts[1].strip())
    tier = parts[2].strip().lower() if len(parts) >= 3 else "protected"
    return ContractRoute(method=method, path=path, tier=tier)


def verify_http_service(
    base_url: str,
    routes: list[ContractRoute],
    *,
    user_token: str | None = None,
    other_owner_paths: list[str] | None = None,
    health_path: str | None = None,
    allow_remote: bool = False,
    timeout_s: float = 10.0,
    transport: httpx.BaseTransport | None = None,
) -> RuntimeVerificationReport:
    """Execute 7 stack-agnostic defensive HTTP contract checks against any running service."""
    _enforce_sandbox_host(base_url, allow_remote=allow_remote)
    clean_base = base_url.rstrip("/")

    # Deduplicate routes while keeping order
    seen: set[tuple[str, str]] = set()
    unique_routes: list[ContractRoute] = []
    for r in routes:
        key = (r.method, r.path)
        if key not in seen:
            seen.add(key)
            unique_routes.append(r)

    findings: list[RuntimeFinding] = []
    checks_executed = 0
    checks_passed = 0

    client_kwargs: dict[str, Any] = {
        "base_url": clean_base,
        "timeout": timeout_s,
        "follow_redirects": False,
        "trust_env": bool(allow_remote),
    }
    if transport is not None:
        client_kwargs["transport"] = transport

    with httpx.Client(**client_kwargs) as client:
        # 1 & 2. Protected route auth & invalid Bearer rejection
        for r in unique_routes:
            if r.tier == "public":
                continue
            loc = f"{r.method} {r.path}"

            checks_executed += 1
            anon_resp = client.request(r.method, r.path)
            if anon_resp.status_code in (401, 403):
                checks_passed += 1
            else:
                findings.append(
                    RuntimeFinding(
                        rule_id="TDS-HTTP-001",
                        severity="HIGH",
                        file=loc,
                        line=1,
                        message=f"Protected endpoint `{loc}` allowed unauthenticated request (HTTP {anon_resp.status_code}, expected 401/403).",
                    )
                )

            checks_executed += 1
            bad_resp = client.request(r.method, r.path, headers={"Authorization": "Bearer invalid.defensive.token"})
            if bad_resp.status_code in (401, 403):
                checks_passed += 1
            else:
                findings.append(
                    RuntimeFinding(
                        rule_id="TDS-HTTP-002",
                        severity="HIGH",
                        file=loc,
                        line=1,
                        message=f"Protected endpoint `{loc}` did not reject invalid Bearer token (HTTP {bad_resp.status_code}).",
                    )
                )

            # 3. Non-admin RBAC boundary check
            if user_token and r.tier == "admin_only":
                checks_executed += 1
                rbac_resp = client.request(r.method, r.path, headers={"Authorization": f"Bearer {user_token}"})
                if rbac_resp.status_code == 403:
                    checks_passed += 1
                else:
                    findings.append(
                        RuntimeFinding(
                            rule_id="TDS-HTTP-003",
                            severity="HIGH",
                            file=loc,
                            line=1,
                            message=f"Admin endpoint `{loc}` did not return 403 for standard user token (got HTTP {rbac_resp.status_code}).",
                        )
                    )

        # 4. Cross-owner BOLA/IDOR boundary check
        if user_token and other_owner_paths:
            for owner_path in other_owner_paths:
                concrete = _materialize_path(owner_path)
                checks_executed += 1
                own_resp = client.get(concrete, headers={"Authorization": f"Bearer {user_token}"})
                if own_resp.status_code in (403, 404):
                    checks_passed += 1
                else:
                    findings.append(
                        RuntimeFinding(
                            rule_id="TDS-HTTP-004",
                            severity="HIGH",
                            file=f"GET {concrete}",
                            line=1,
                            message=f"Cross-owner resource `GET {concrete}` returned HTTP {own_resp.status_code} (expected 403/404).",
                        )
                    )

        # 5 & 7. Baseline HTTP security headers & CORS reflection check
        probe_path = health_path
        if not probe_path:
            pub_gets = [r.path for r in unique_routes if r.tier == "public" and r.method == "GET"]
            probe_path = pub_gets[0] if pub_gets else (unique_routes[0].path if unique_routes else "/health")

        checks_executed += 1
        hdr_resp = client.get(probe_path)
        hdrs = {k.lower(): v for k, v in hdr_resp.headers.items()}
        missing_hdrs: list[str] = []
        if hdrs.get("x-content-type-options", "").lower() != "nosniff":
            missing_hdrs.append("X-Content-Type-Options: nosniff")
        if "x-frame-options" not in hdrs and "content-security-policy" not in hdrs:
            missing_hdrs.append("X-Frame-Options or Content-Security-Policy")
        if not missing_hdrs:
            checks_passed += 1
        else:
            findings.append(
                RuntimeFinding(
                    rule_id="TDS-HTTP-005",
                    severity="MEDIUM",
                    file=f"GET {probe_path}",
                    line=1,
                    message=f"Missing baseline HTTP security headers on `{probe_path}`: {', '.join(missing_hdrs)}.",
                )
            )

        checks_executed += 1
        cors_resp = client.options(
            probe_path,
            headers={
                "Origin": UNTRUSTED_CHECK_ORIGIN,
                "Access-Control-Request-Method": "GET",
            },
        )
        cors_hdrs = {k.lower(): v for k, v in cors_resp.headers.items()}
        acao = cors_hdrs.get("access-control-allow-origin", "").strip()
        acac = cors_hdrs.get("access-control-allow-credentials", "").strip().lower()
        if acac == "true" and acao in {UNTRUSTED_CHECK_ORIGIN, "*"}:
            findings.append(
                RuntimeFinding(
                    rule_id="TDS-HTTP-007",
                    severity="HIGH",
                    file=f"OPTIONS {probe_path}",
                    line=1,
                    message=f"CORS reflected untrusted/wildcard origin (`{acao}`) with Access-Control-Allow-Credentials: true.",
                )
            )
        else:
            checks_passed += 1

        # 6. Sensitive JSON field non-exposure on accessible GET endpoints
        dto_targets: list[tuple[str, dict[str, str]]] = [(probe_path, {})]
        if user_token:
            for r in unique_routes:
                if r.method == "GET" and r.tier in {"protected", "public"}:
                    dto_targets.append((r.path, {"Authorization": f"Bearer {user_token}"}))
        seen_dto: set[tuple[str, bool]] = set()
        for path, hdr_map in dto_targets[:10]:
            dkey = (path, bool(hdr_map))
            if dkey in seen_dto:
                continue
            seen_dto.add(dkey)
            checks_executed += 1
            dto_resp = client.get(path, headers=hdr_map)
            leaked: list[str] = []
            if 200 <= dto_resp.status_code < 300:
                try:
                    leaked = _find_sensitive_keys(dto_resp.json())
                except ValueError:
                    leaked = []
            if leaked:
                findings.append(
                    RuntimeFinding(
                        rule_id="TDS-HTTP-006",
                        severity="HIGH",
                        file=f"GET {path}",
                        line=1,
                        message=f"HTTP 200 JSON response from `GET {path}` exposed sensitive key(s): {', '.join(leaked)}.",
                    )
                )
            else:
                checks_passed += 1

    return RuntimeVerificationReport(
        base_url=clean_base,
        verified_at_utc=datetime.now(timezone.utc).isoformat(),
        routes_checked=len(unique_routes),
        checks_executed=checks_executed,
        checks_passed=checks_passed,
        findings=findings,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stack-agnostic defensive HTTP/OpenAPI contract verifier.")
    parser.add_argument("--base-url", required=True, help="Running service base URL (loopback default).")
    parser.add_argument("--openapi", default=None, help="OpenAPI JSON path or URL path (e.g. /openapi.json).")
    parser.add_argument("--audit-json", type=Path, default=None, help="Audit JSON to import route inventory.")
    parser.add_argument("--route", action="append", default=[], help="Explicit route spec METHOD:/path[:tier].")
    parser.add_argument("--user-token", default=None, help="Standard non-admin Bearer token for RBAC/IDOR checks.")
    parser.add_argument("--other-owner-path", action="append", default=[], help="Other-owner path to verify 403/404.")
    parser.add_argument("--health-path", default=None, help="Probe path for security headers & CORS check.")
    parser.add_argument("--allow-remote", action="store_true", help="Explicit opt-in for non-loopback hosts.")
    parser.add_argument("--json-out", type=Path, default=None, help="Write verification JSON report.")
    parser.add_argument("--sarif-out", type=Path, default=None, help="Write SARIF 2.1.0 report.")
    args = parser.parse_args(argv)

    routes: list[ContractRoute] = []
    if args.openapi:
        oa_path = Path(args.openapi)
        if oa_path.exists():
            spec = json.loads(oa_path.read_text(encoding="utf-8"))
        else:
            _enforce_sandbox_host(args.base_url, allow_remote=args.allow_remote)
            oa_url = args.openapi if args.openapi.startswith("http") else f"{args.base_url.rstrip('/')}/{args.openapi.lstrip('/')}"
            spec = httpx.get(oa_url, timeout=10.0).json()
        routes.extend(load_routes_from_openapi(spec))

    if args.audit_json:
        audit_data = json.loads(args.audit_json.read_text(encoding="utf-8"))
        routes.extend(load_routes_from_audit_json(audit_data))

    for spec_str in args.route:
        routes.append(parse_cli_route_spec(spec_str))

    report = verify_http_service(
        args.base_url,
        routes,
        user_token=args.user_token,
        other_owner_paths=args.other_owner_path,
        health_path=args.health_path,
        allow_remote=args.allow_remote,
    )
    payload = report.to_dict()

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.sarif_out:
        from reporting.sarif_export import export_sarif

        export_sarif(payload, args.sarif_out)

    print(
        f"[verify-http] url={report.base_url} passed={report.passed} "
        f"checks={report.checks_passed}/{report.checks_executed} findings={len(report.findings)}"
    )
    for f in report.findings:
        print(f"  [{f.severity}] {f.rule_id} ({f.file}) - {f.message}")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
