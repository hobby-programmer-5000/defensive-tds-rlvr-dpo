"""Multi-Stack Deterministic Defensive TDS Test Generator (4 Stacks, $0 offline).

Converts deterministic static audit results into runnable defensive security test suites:
  - fastapi        -> pytest + FastAPI TestClient (`test_generated_fastapi_tds.py`)
  - express_nestjs -> Jest + Supertest TypeScript (`defensive_tds.spec.ts`)
  - django         -> Django / DRF APITestCase (`test_generated_django_tds.py`)
  - spring_boot    -> JUnit 5 + Spring MockMvc (`GeneratedDefensiveTdsTest.java`)

Strictly defensive: tests 401/403 boundaries, invalid token rejection, cross-owner 403,
security headers, sensitive field non-exposure, and framework config hardening.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from generator.tds_test_generator import generate_pytest_source
from security.fastapi_auditor import audit_fastapi_repo
from security.multistack_auditor import (
    SUPPORTED_APP_STACKS,
    MultiStackAuditReport,
    audit_repository_multistack,
    detect_stack,
    detect_stacks,
)

PARAM_SEGMENT_RE = re.compile(r"(?::([A-Za-z0-9_]+)|\{([^{}]+)\}|<[^>]+>)")


def _materialize_generic_path(raw_path: str) -> str:
    concrete = PARAM_SEGMENT_RE.sub("1", raw_path)
    if not concrete.startswith("/"):
        concrete = "/" + concrete
    return concrete


def generate_express_jest_source(report: MultiStackAuditReport, *, app_import: str = "../src/app") -> str:
    """Render a runnable Jest + Supertest defensive test suite for Express / NestJS."""
    protected = [
        (r.method.upper(), _materialize_generic_path(r.path))
        for r in report.routes
        if r.has_auth_guard and "/login" not in r.path.lower()
    ]
    if not protected:
        protected = [("GET", "/api/protected")]

    param_routes = [
        (r.method.upper(), _materialize_generic_path(r.path))
        for r in report.routes
        if r.has_auth_guard and PARAM_SEGMENT_RE.search(r.path)
    ]

    routes_literal = ",\n".join(f"  [{json.dumps(m)}, {json.dumps(p)}]" for m, p in protected)
    owner_literal = ",\n".join(f"  [{json.dumps(m)}, {json.dumps(p)}]" for m, p in param_routes)

    owner_block = ""
    if param_routes:
        owner_block = f"""
const OWNER_SCOPED_ROUTES: Array<[string, string]> = [
{owner_literal}
];

describe("Defensive TDS: Cross-owner resource boundary (403)", () => {{
  test.each(OWNER_SCOPED_ROUTES)(
    "%s %s rejects non-owner bearer token with 403/404",
    async (method, routePath) => {{
      const otherUserToken = process.env.TDS_OTHER_USER_TOKEN || "replace-with-user-b-token";
      const res = await (request(app) as any)[method.toLowerCase()](routePath)
        .set("Authorization", `Bearer ${{otherUserToken}}`);
      expect([401, 403, 404]).toContain(res.status);
    }}
  );
}});
"""

    return f'''/**
 * Auto-generated Defensive TDS Security Suite (Express / NestJS — Jest + Supertest).
 * Target: {Path(report.target_root).name} | Routes mapped: {len(report.routes)}
 * Strictly defensive: verifies 401/403 access boundaries, headers, and DTO hygiene.
 */
import request from "supertest";
import app from {json.dumps(app_import)};

const PROTECTED_ROUTES: Array<[string, string]> = [
{routes_literal}
];

const SENSITIVE_FIELDS = ["password", "passwordHash", "hashed_password", "secretKey"];

describe("Defensive TDS: Authentication & Invalid Token Boundaries", () => {{
  test.each(PROTECTED_ROUTES)(
    "%s %s blocks unauthenticated request with 401 or 403",
    async (method, routePath) => {{
      const res = await (request(app) as any)[method.toLowerCase()](routePath);
      expect([401, 403]).toContain(res.status);
    }}
  );

  test.each(PROTECTED_ROUTES)(
    "%s %s blocks invalid Bearer token with 401 or 403",
    async (method, routePath) => {{
      const res = await (request(app) as any)[method.toLowerCase()](routePath)
        .set("Authorization", "Bearer invalid.defensive.token");
      expect([401, 403]).toContain(res.status);
    }}
  );
}});
{owner_block}
describe("Defensive TDS: Baseline HTTP Security Headers & DTO Hygiene", () => {{
  test("Response includes baseline Helmet / hardening headers", async () => {{
    const res = await request(app).get("/health");
    expect(res.headers["x-content-type-options"]).toBe("nosniff");
    expect(res.headers["x-frame-options"]).toBeDefined();
  }});

  test("Responses never leak sensitive credential fields", async () => {{
    const res = await request(app).get("/health");
    const serialized = JSON.stringify(res.body || {{}});
    for (const field of SENSITIVE_FIELDS) {{
      expect(serialized).not.toContain(`"${{field}}"`);
    }}
  }});
}});
'''


def generate_django_testcase_source(report: MultiStackAuditReport) -> str:
    """Render a runnable Django / DRF APITestCase defensive security test module."""
    protected = [
        (r.method.upper(), _materialize_generic_path(r.path))
        for r in report.routes
        if r.has_auth_guard
    ]
    if not protected:
        protected = [("GET", "/api/me/")]

    routes_literal = "\n".join(f"    ({m!r}, {p!r})," for m, p in protected)
    return f'''"""Auto-generated Defensive TDS Security Suite (Django / DRF APITestCase).

Target: {Path(report.target_root).name} | Routes mapped: {len(report.routes)}
Strictly defensive: checks settings hardening, cookie flags, and 401/403 route guards.
"""

from __future__ import annotations

from django.conf import settings
from django.test import TestCase

try:
    from rest_framework.test import APIClient as _Client
except ImportError:
    from django.test import Client as _Client


PROTECTED_ROUTES = [
{routes_literal}
]


class GeneratedDjangoDefensiveTdsTests(TestCase):
    def setUp(self) -> None:
        self.client = _Client()

    def test_production_debug_and_allowed_hosts_hardening(self) -> None:
        self.assertFalse(getattr(settings, "DEBUG", False), "DEBUG must be False outside local dev.")
        allowed = getattr(settings, "ALLOWED_HOSTS", [])
        self.assertNotIn("*", allowed, "ALLOWED_HOSTS must not contain wildcard '*'.")

    def test_cookie_security_flags_enabled(self) -> None:
        self.assertTrue(getattr(settings, "SESSION_COOKIE_HTTPONLY", False))
        self.assertTrue(getattr(settings, "CSRF_COOKIE_HTTPONLY", False))

    def test_protected_routes_reject_anonymous_and_invalid_tokens(self) -> None:
        for method, path in PROTECTED_ROUTES:
            caller = getattr(self.client, method.lower(), self.client.get)
            anon_resp = caller(path)
            self.assertIn(
                anon_resp.status_code,
                (401, 403),
                f"Anonymous {{method}} {{path}} returned {{anon_resp.status_code}}",
            )
            bad_resp = caller(path, HTTP_AUTHORIZATION="Bearer invalid.defensive.token")
            self.assertIn(
                bad_resp.status_code,
                (401, 403),
                f"Invalid token {{method}} {{path}} returned {{bad_resp.status_code}}",
            )
'''


def generate_spring_mockmvc_source(
    report: MultiStackAuditReport,
    *,
    package_name: str = "com.example.security",
) -> str:
    """Render a runnable JUnit 5 + Spring MockMvc defensive security test class."""
    protected = [
        (r.method.upper(), _materialize_generic_path(r.path))
        for r in report.routes
        if r.has_auth_guard
    ]
    if not protected:
        protected = [("GET", "/api/items/1")]

    route_cases = []
    for idx, (method, path) in enumerate(protected, start=1):
        builder = method.lower()
        if builder not in {"get", "post", "put", "patch", "delete"}:
            builder = "get"
        route_cases.append(
            f'''    @Test
    void route{idx}_blocksUnauthenticatedAndInvalidToken() throws Exception {{
        mockMvc.perform({builder}({json.dumps(path)}))
            .andExpect(status().is4xxClientError());

        mockMvc.perform({builder}({json.dumps(path)})
                .header("Authorization", "Bearer invalid.defensive.token"))
            .andExpect(status().is4xxClientError());
    }}'''
        )

    cases_block = "\n\n".join(route_cases)
    return f'''package {package_name};

import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.web.servlet.AutoConfigureMockMvc;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.test.web.servlet.MockMvc;

import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.*;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.*;

/**
 * Auto-generated Defensive TDS Security Suite (Spring Boot — JUnit 5 + MockMvc).
 * Target: {Path(report.target_root).name} | Routes mapped: {len(report.routes)}
 */
@SpringBootTest
@AutoConfigureMockMvc
class GeneratedDefensiveTdsTest {{

    @Autowired
    private MockMvc mockMvc;

{cases_block}

    @Test
    void sensitiveActuatorEndpointsAreNotPubliclyExposed() throws Exception {{
        mockMvc.perform(get("/actuator/env"))
            .andExpect(status().is4xxClientError());
        mockMvc.perform(get("/actuator/beans"))
            .andExpect(status().is4xxClientError());
    }}

    @Test
    void baselineSecurityHeadersPresent() throws Exception {{
        mockMvc.perform(get("/actuator/health"))
            .andExpect(header().string("X-Content-Type-Options", "nosniff"));
    }}
}}
'''


def generate_flask_pytest_source(report: MultiStackAuditReport) -> str:
    """Render a runnable pytest + Flask test_client defensive security suite."""
    protected = [(r.method.upper(), _materialize_generic_path(r.path)) for r in report.routes if r.has_auth_guard]
    if not protected:
        protected = [("GET", "/api/me")]
    routes_literal = "\n".join(f"    ({m!r}, {p!r})," for m, p in protected)
    return f'''"""Auto-generated Defensive TDS Security Suite (Flask — pytest).
Target: {Path(report.target_root).name} | Routes mapped: {len(report.routes)}
"""
import pytest

PROTECTED_ROUTES = [
{routes_literal}
]


def test_flask_security_config_hardening(app):
    assert not app.config.get("DEBUG", False), "Flask DEBUG must be False in production."
    assert app.config.get("SESSION_COOKIE_HTTPONLY", False) is True
    assert app.config.get("SESSION_COOKIE_SECURE", False) is True


@pytest.mark.parametrize("method,path", PROTECTED_ROUTES)
def test_flask_protected_routes_block_unauthenticated_and_invalid_token(client, method, path):
    anon = client.open(path, method=method)
    assert anon.status_code in (401, 403)
    bad = client.open(path, method=method, headers={{"Authorization": "Bearer invalid.defensive.token"}})
    assert bad.status_code in (401, 403)
'''


def generate_nextjs_spec_source(report: MultiStackAuditReport) -> str:
    """Render a runnable Vitest/Jest HTTP contract defensive suite for Next.js App Router."""
    protected = [(r.method.upper(), _materialize_generic_path(r.path)) for r in report.routes if r.has_auth_guard]
    if not protected:
        protected = [("GET", "/api/me")]
    routes_literal = ",\n".join(f"  [{json.dumps(m)}, {json.dumps(p)}]" for m, p in protected)
    return f'''/**
 * Auto-generated Defensive TDS Security Suite (Next.js App Router — Vitest/Jest).
 * Target: {Path(report.target_root).name} | Routes mapped: {len(report.routes)}
 */
const BASE_URL = process.env.TDS_BASE_URL || "http://127.0.0.1:3000";

const PROTECTED_ROUTES: Array<[string, string]> = [
{routes_literal}
];

describe("Defensive TDS: Next.js API Route Auth & Security Headers", () => {{
  test.each(PROTECTED_ROUTES)("%s %s blocks anonymous and invalid tokens", async (method, routePath) => {{
    const anon = await fetch(`${{BASE_URL}}${{routePath}}`, {{ method }});
    expect([401, 403]).toContain(anon.status);

    const bad = await fetch(`${{BASE_URL}}${{routePath}}`, {{
      method,
      headers: {{ Authorization: "Bearer invalid.defensive.token" }},
    }});
    expect([401, 403]).toContain(bad.status);
  }});

  test("Baseline HTTP security headers configured in next.config", async () => {{
    const res = await fetch(`${{BASE_URL}}/`);
    expect(res.headers.get("x-content-type-options")).toBe("nosniff");
    expect(res.headers.get("x-frame-options") || res.headers.get("content-security-policy")).toBeTruthy();
  }});
}});
'''


def generate_go_httptest_source(report: MultiStackAuditReport, *, package_name: str = "main") -> str:
    """Render a runnable Go `testing` + `net/http/httptest` defensive test suite."""
    protected = [
        ("GET" if r.method.upper() == "ANY" else r.method.upper(), _materialize_generic_path(r.path))
        for r in report.routes
        if r.has_auth_guard
    ]
    if not protected:
        protected = [("GET", "/api/items/1")]
    cases = "\n".join(f'\t\t{{{json.dumps(m)}, {json.dumps(p)}}},' for m, p in protected)
    return f'''// Auto-generated Defensive TDS Security Suite (Go — testing + net/http/httptest).
// Target: {Path(report.target_root).name} | Routes mapped: {len(report.routes)}
package {package_name}

import (
\t"net/http"
\t"net/http/httptest"
\t"testing"
)

func TestDefensiveTDSProtectedRoutes(t *testing.T) {{
\thandler := NewRouter() // Replace with your Gin/Echo/Chi/http.Handler constructor
\tcases := []struct {{
\t\tmethod string
\t\tpath   string
\t}}{{
{cases}
\t}}

\tfor _, tc := range cases {{
\t\treq := httptest.NewRequest(tc.method, tc.path, nil)
\t\trec := httptest.NewRecorder()
\t\thandler.ServeHTTP(rec, req)
\t\tif rec.Code != http.StatusUnauthorized && rec.Code != http.StatusForbidden {{
\t\t\tt.Fatalf("unauthenticated %s %s returned %d (expected 401/403)", tc.method, tc.path, rec.Code)
\t\t}}

\t\tbadReq := httptest.NewRequest(tc.method, tc.path, nil)
\t\tbadReq.Header.Set("Authorization", "Bearer invalid.defensive.token")
\t\tbadRec := httptest.NewRecorder()
\t\thandler.ServeHTTP(badRec, badReq)
\t\tif badRec.Code != http.StatusUnauthorized && badRec.Code != http.StatusForbidden {{
\t\t\tt.Fatalf("invalid token %s %s returned %d (expected 401/403)", tc.method, tc.path, badRec.Code)
\t\t}}
\t}}
}}
'''


def generate_aspnet_xunit_source(report: MultiStackAuditReport, *, namespace: str = "DefensiveTds.Tests") -> str:
    """Render a runnable C# xUnit + WebApplicationFactory<Program> defensive security suite."""
    protected = [(r.method.upper(), _materialize_generic_path(r.path)) for r in report.routes if r.has_auth_guard]
    if not protected:
        protected = [("GET", "/api/orders/1")]
    inline_data = "\n".join(f'    [InlineData({json.dumps(m)}, {json.dumps(p)})]' for m, p in protected)
    return f'''// Auto-generated Defensive TDS Security Suite (ASP.NET Core — xUnit + WebApplicationFactory).
// Target: {Path(report.target_root).name} | Routes mapped: {len(report.routes)}
using System.Net;
using System.Net.Http.Headers;
using Microsoft.AspNetCore.Mvc.Testing;
using Xunit;

namespace {namespace};

public class GeneratedDefensiveTdsTests : IClassFixture<WebApplicationFactory<Program>>
{{
    private readonly HttpClient _client;

    public GeneratedDefensiveTdsTests(WebApplicationFactory<Program> factory)
    {{
        _client = factory.CreateClient(new WebApplicationFactoryClientOptions {{ AllowAutoRedirect = false }});
    }}

    [Theory]
{inline_data}
    public async Task ProtectedRoutes_BlockUnauthenticatedAndInvalidToken(string method, string path)
    {{
        using var anonReq = new HttpRequestMessage(new HttpMethod(method), path);
        var anonResp = await _client.SendAsync(anonReq);
        Assert.Contains(anonResp.StatusCode, new[] {{ HttpStatusCode.Unauthorized, HttpStatusCode.Forbidden }});

        using var badReq = new HttpRequestMessage(new HttpMethod(method), path);
        badReq.Headers.Authorization = new AuthenticationHeaderValue("Bearer", "invalid.defensive.token");
        var badResp = await _client.SendAsync(badReq);
        Assert.Contains(badResp.StatusCode, new[] {{ HttpStatusCode.Unauthorized, HttpStatusCode.Forbidden }});
    }}
}}
'''


def generate_rails_rspec_source(report: MultiStackAuditReport) -> str:
    """Render a runnable Ruby on Rails RSpec request security suite."""
    protected = [(r.method.upper(), _materialize_generic_path(r.path)) for r in report.routes if r.has_auth_guard]
    if not protected:
        protected = [("GET", "/api/orders/1")]
    specs = "\n".join(
        f'  it "blocks unauthenticated {m} {p}" do\n'
        f'    {m.lower()} {json.dumps(p)}\n'
        f'    expect([401, 403, 302]).to include(response.status)\n'
        f'  end\n'
        for m, p in protected
    )
    return f'''# Auto-generated Defensive TDS Security Suite (Ruby on Rails — RSpec Request Spec).
# Target: {Path(report.target_root).name} | Routes mapped: {len(report.routes)}
require "rails_helper"

RSpec.describe "Defensive TDS Auth Boundaries", type: :request do
{specs}
end
'''


def generate_laravel_phpunit_source(report: MultiStackAuditReport) -> str:
    """Render a runnable PHP Laravel PHPUnit defensive test class."""
    protected = [(r.method.upper(), _materialize_generic_path(r.path)) for r in report.routes if r.has_auth_guard]
    if not protected:
        protected = [("GET", "/api/orders/1")]
    checks = "\n".join(
        f'        $this->assertContains($this->json({json.dumps(m)}, {json.dumps(p)})->getStatusCode(), [401, 403]);\n'
        f'        $this->assertContains($this->withToken("invalid.defensive.token")->json({json.dumps(m)}, {json.dumps(p)})->getStatusCode(), [401, 403]);'
        for m, p in protected
    )
    return f'''<?php
// Auto-generated Defensive TDS Security Suite (PHP Laravel — PHPUnit).
// Target: {Path(report.target_root).name} | Routes mapped: {len(report.routes)}

namespace Tests\\Feature;

use Tests\\TestCase;

class GeneratedDefensiveTdsTest extends TestCase
{{
    public function test_protected_routes_block_unauthenticated_and_invalid_tokens(): void
    {{
{checks}
    }}

    public function test_app_debug_disabled_outside_local(): void
    {{
        if (config('app.env') === 'production') {{
            $this->assertFalse((bool) config('app.debug'));
        }} else {{
            $this->assertTrue(true);
        }}
    }}
}}
'''


def generate_rust_axum_test_source(report: MultiStackAuditReport) -> str:
    """Render a runnable Rust `tokio::test` + `tower::ServiceExt` defensive security test."""
    protected = [(r.method.upper(), _materialize_generic_path(r.path)) for r in report.routes if r.has_auth_guard]
    if not protected:
        protected = [("GET", "/api/orders/1")]
    entries = "\n".join(f'        ({json.dumps(m)}, {json.dumps(p)}),' for m, p in protected)
    return f'''// Auto-generated Defensive TDS Security Suite (Rust Axum/Tower — tokio::test).
// Target: {Path(report.target_root).name} | Routes mapped: {len(report.routes)}
use axum::{{body::Body, http::{{Request, StatusCode}}}};
use tower::ServiceExt;

#[tokio::test]
async fn defensive_tds_protected_routes_reject_unauthenticated_and_invalid_tokens() {{
    let app = crate::build_router(); // Replace with your Axum Router builder
    let cases = [
{entries}
    ];

    for (method, path) in cases {{
        let anon_req = Request::builder().method(method).uri(path).body(Body::empty()).unwrap();
        let anon_resp = app.clone().oneshot(anon_req).await.unwrap();
        assert!(
            anon_resp.status() == StatusCode::UNAUTHORIZED || anon_resp.status() == StatusCode::FORBIDDEN,
            "unauthenticated {{method}} {{path}} returned {{}}", anon_resp.status()
        );

        let bad_req = Request::builder()
            .method(method)
            .uri(path)
            .header("Authorization", "Bearer invalid.defensive.token")
            .body(Body::empty())
            .unwrap();
        let bad_resp = app.clone().oneshot(bad_req).await.unwrap();
        assert!(
            bad_resp.status() == StatusCode::UNAUTHORIZED || bad_resp.status() == StatusCode::FORBIDDEN,
            "invalid token {{method}} {{path}} returned {{}}", bad_resp.status()
        );
    }}
}}
'''


DEFAULT_FILENAMES = {
    "fastapi": "test_generated_fastapi_tds.py",
    "flask": "test_generated_flask_tds.py",
    "django": "test_generated_django_tds.py",
    "express_nestjs": "defensive_tds.spec.ts",
    "nextjs": "defensive_tds.next.spec.ts",
    "spring_boot": "GeneratedDefensiveTdsTest.java",
    "go_web": "defensive_tds_test.go",
    "aspnet_core": "GeneratedDefensiveTdsTests.cs",
    "rails": "defensive_tds_spec.rb",
    "laravel": "GeneratedDefensiveTdsTest.php",
    "rust_web": "defensive_tds_test.rs",
}

_GENERATOR_MAP = {
    "express_nestjs": generate_express_jest_source,
    "django": generate_django_testcase_source,
    "spring_boot": generate_spring_mockmvc_source,
    "flask": generate_flask_pytest_source,
    "nextjs": generate_nextjs_spec_source,
    "go_web": generate_go_httptest_source,
    "aspnet_core": generate_aspnet_xunit_source,
    "rails": generate_rails_rspec_source,
    "laravel": generate_laravel_phpunit_source,
    "rust_web": generate_rust_axum_test_source,
}


def generate_multistack_tests(
    target_path: Path,
    *,
    stack: str = "auto",
    out_path: Path | None = None,
) -> tuple[str, str, str]:
    """Auto-detect stack and generate a runnable defensive test file for any of the 11 app stacks."""
    chosen = detect_stack(target_path) if stack == "auto" else stack

    if chosen == "fastapi":
        fa_report = audit_fastapi_repo(target_path)
        code = generate_pytest_source(fa_report)
    elif chosen in _GENERATOR_MAP:
        ms_report = audit_repository_multistack(target_path, stack=chosen)
        code = _GENERATOR_MAP[chosen](ms_report)
    else:
        raise ValueError(f"Unsupported stack '{chosen}'. Supported: {SUPPORTED_APP_STACKS}")

    default_name = DEFAULT_FILENAMES[chosen]
    if out_path is not None:
        final_out = out_path / default_name if (out_path.is_dir() or not out_path.suffix) else out_path
        final_out.parent.mkdir(parents=True, exist_ok=True)
        final_out.write_text(code, encoding="utf-8")
        return chosen, str(final_out), code

    return chosen, default_name, code


def generate_polyglot_tests(target_path: Path, out_dir: Path) -> list[tuple[str, str]]:
    """Generate native defensive test suites for EVERY app stack detected in a polyglot repository."""
    detected = [st for st in detect_stacks(target_path, include_infra=False) if st in DEFAULT_FILENAMES]
    generated: list[tuple[str, str]] = []
    out_dir.mkdir(parents=True, exist_ok=True)
    for st in detected:
        _, written, _ = generate_multistack_tests(target_path, stack=st, out_path=out_dir)
        generated.append((st, written))
    return generated


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate defensive TDS test suites for 11 backend stacks.")
    parser.add_argument("target", type=Path, help="Repository root directory.")
    parser.add_argument(
        "--stack",
        choices=("auto",) + SUPPORTED_APP_STACKS,
        default="auto",
    )
    parser.add_argument("--polyglot", action="store_true", help="Generate tests for ALL detected stacks in --out dir.")
    parser.add_argument("--out", type=Path, default=None, help="Output file or directory path.")
    args = parser.parse_args(argv)

    if args.polyglot:
        target_dir = args.out or Path("generated_tds_tests")
        results = generate_polyglot_tests(args.target, target_dir)
        for st, written in results:
            print(f"[multistack_test_generator] stack={st} -> {written}")
        return 0

    stack_used, out_name, code = generate_multistack_tests(args.target, stack=args.stack, out_path=args.out)
    if args.out is None:
        print(code)
    else:
        print(f"[multistack_test_generator] stack={stack_used} -> {out_name} ({len(code.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
