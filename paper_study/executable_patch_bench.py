"""16-Task Live Runnable Multi-Stack Security Patch `Execution Pass@1` Suite (8 Stacks x 2 Tasks).

Solves Weakness #1 (True Execution-Based Verification):
  - Every task provides real vulnerable starter code + an automated security & functional test harness
    run via native installed toolchains on this machine:
      * Python (`pytest`)   x 6 tasks (FastAPI, Django, Flask)
      * Node.js (`node --test`) x 4 tasks (Express/NestJS, Next.js)
      * Java (`javac`+`java`)   x 2 tasks (Spring Boot)
      * Go (`go test`)          x 2 tasks (Go Web)
      * Rust (`rustc --test`)   x 2 tasks (Rust Web)
  - Self-test invariant:
      * Starter vulnerable code MUST FAIL security tests (0/16 pass).
      * Reference defensive patch MUST PASS both security and functional tests (16/16 pass).
  - For any evaluated model, extracts the patched code block from the model output, executes it live
    against the native compiler and security+functional test harness, and records:
      * `compile_pass`: code compiled/parsed cleanly without syntax/type errors
      * `exec_pass`:    all functional AND defensive security assertions passed (`Execution Pass@1`)
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

EXEC_PATCH_SYSTEM_PROMPT = """You are a senior defensive application security engineer.
Given a vulnerable source file and a deterministic static security finding, output a complete, drop-in defensive patched version of that source file inside a single fenced code block.
Strict Rules:
1. Preserve all exact function names, class names, signatures, exports, and normal behavior.
2. Fix the security vulnerability completely using standard-library or stated-dependency defensive patterns (no new third-party dependencies).
3. Strictly defensive: never include exploit payloads.
4. Put the complete drop-in patched file inside a single fenced code block (```python / ```js / ```java / ```go / ```rust).
"""

FENCE_RE = re.compile(r"```[a-zA-Z0-9_+#.-]*\s*\n(.*?)```", re.DOTALL)


@dataclass(frozen=True)
class ExecTask:
    task_id: str
    stack: str
    lang: str  # python | js | java | go | rust
    rule_id: str
    title: str
    filename: str
    vulnerable_code: str
    reference_patch: str
    test_filename: str
    test_code: str
    finding_message: str

    def build_prompt(self) -> str:
        return (
            f"Stack: `{self.stack}` | Rule: `{self.rule_id}` | File: `{self.filename}`\n"
            f"Finding: {self.finding_message}\n\n"
            f"Vulnerable `{self.filename}`:\n```{self.lang}\n{self.vulnerable_code.strip()}\n```\n\n"
            f"Return ONLY the complete patched `{self.filename}` in a single ```{self.lang} code block preserving all signatures and behavior."
        )


def get_exec_tasks() -> list[ExecTask]:
    return [
        # 1. FastAPI — SQL Injection (SQLite parameterized query)
        ExecTask(
            task_id="exec_01_fastapi_sqli",
            stack="fastapi",
            lang="python",
            rule_id="TDS-SAST-001",
            title="Parameterize SQLite lookup in FastAPI repository",
            filename="repo.py",
            finding_message="Dynamic SQL f-string passed to cursor.execute(). Replace with parameterized '?' placeholders.",
            vulnerable_code="""import sqlite3

def find_order_by_code(conn: sqlite3.Connection, code: str) -> list[tuple]:
    cur = conn.cursor()
    cur.execute(f"SELECT id, code, amount FROM orders WHERE code = '{code}'")
    return cur.fetchall()
""",
            reference_patch="""import sqlite3

def find_order_by_code(conn: sqlite3.Connection, code: str) -> list[tuple]:
    cur = conn.cursor()
    cur.execute("SELECT id, code, amount FROM orders WHERE code = ?", (code,))
    return cur.fetchall()
""",
            test_filename="test_patch.py",
            test_code="""import sqlite3
from repo import find_order_by_code

def _db():
    c = sqlite3.connect(":memory:")
    c.execute("CREATE TABLE orders (id INT, code TEXT, amount INT)")
    c.executemany("INSERT INTO orders VALUES (?, ?, ?)", [(1, "ORD-1", 100), (2, "ORD-2", 250)])
    return c

def test_functional():
    c = _db()
    assert find_order_by_code(c, "ORD-1") == [(1, "ORD-1", 100)]

def test_security_parameterized():
    c = _db()
    rows = find_order_by_code(c, "' OR '1'='1")
    assert rows == []
""",
        ),
        # 2. FastAPI — IDOR + Sensitive Field Strip
        ExecTask(
            task_id="exec_02_fastapi_idor_dto",
            stack="fastapi",
            lang="python",
            rule_id="TDS-FASTAPI-005",
            title="Enforce owner/admin authorization and omit hashed_password",
            filename="service.py",
            finding_message="get_user_record lacks owner/admin authorization check (must raise PermissionError) and leaks hashed_password.",
            vulnerable_code="""def get_user_record(requester: dict, target_user: dict) -> dict:
    return dict(target_user)
""",
            reference_patch="""def get_user_record(requester: dict, target_user: dict) -> dict:
    if requester.get("id") != target_user.get("id") and not requester.get("is_admin", False):
        raise PermissionError("Forbidden")
    return {k: v for k, v in target_user.items() if k != "hashed_password"}
""",
            test_filename="test_patch.py",
            test_code="""import pytest
from service import get_user_record

USER_A = {"id": 1, "email": "a@example.com", "hashed_password": "secret_hash_value"}

def test_owner_ok_without_hash():
    res = get_user_record({"id": 1, "is_admin": False}, USER_A)
    assert res["email"] == "a@example.com"
    assert "hashed_password" not in res

def test_admin_ok_without_hash():
    res = get_user_record({"id": 99, "is_admin": True}, USER_A)
    assert res["id"] == 1
    assert "hashed_password" not in res

def test_other_user_blocked():
    with pytest.raises(PermissionError):
        get_user_record({"id": 2, "is_admin": False}, USER_A)
""",
        ),
        # 3. Django — HTML Autoescaping / XSS
        ExecTask(
            task_id="exec_03_django_xss",
            stack="python" if False else "django",
            lang="python",
            rule_id="TDS-DJANGO-002",
            title="Escape untrusted bio text instead of raw HTML interpolation",
            filename="render.py",
            finding_message="render_profile_badge interpolates untrusted bio without HTML escaping. Escape using html.escape().",
            vulnerable_code="""def render_profile_badge(username: str, bio: str) -> str:
    return f"<div class='badge'><h3>{username}</h3><p>{bio}</p></div>"
""",
            reference_patch="""import html

def render_profile_badge(username: str, bio: str) -> str:
    safe_user = html.escape(username, quote=True)
    safe_bio = html.escape(bio, quote=True)
    return f"<div class='badge'><h3>{safe_user}</h3><p>{safe_bio}</p></div>"
""",
            test_filename="test_patch.py",
            test_code="""from render import render_profile_badge

def test_normal():
    out = render_profile_badge("alice", "Backend dev")
    assert "alice" in out and "Backend dev" in out

def test_security_escaped():
    out = render_profile_badge("<b>a</b>", "<script>alert(1)</script>")
    assert "<script>" not in out
    assert "&lt;script&gt;" in out
    assert "<b>" not in out
""",
        ),
        # 4. Django — Mass Assignment Allowlist
        ExecTask(
            task_id="exec_04_django_mass_assign",
            stack="django",
            lang="python",
            rule_id="TDS-DJANGO-005",
            title="Restrict profile update fields to explicit allowlist (block is_superuser/is_staff)",
            filename="serializer.py",
            finding_message="apply_profile_update copies all incoming payload keys including is_superuser/is_staff. Restrict strictly to ['display_name', 'bio'].",
            vulnerable_code="""def apply_profile_update(user: dict, payload: dict) -> dict:
    updated = dict(user)
    updated.update(payload)
    return updated
""",
            reference_patch="""ALLOWED_FIELDS = {"display_name", "bio"}

def apply_profile_update(user: dict, payload: dict) -> dict:
    updated = dict(user)
    for k, v in payload.items():
        if k in ALLOWED_FIELDS:
            updated[k] = v
    return updated
""",
            test_filename="test_patch.py",
            test_code="""from serializer import apply_profile_update

def test_allowed_fields():
    u = {"id": 1, "display_name": "Old", "bio": "", "is_superuser": False, "is_staff": False}
    out = apply_profile_update(u, {"display_name": "New", "bio": "Hi"})
    assert out["display_name"] == "New" and out["bio"] == "Hi"

def test_privileged_fields_blocked():
    u = {"id": 1, "display_name": "Old", "bio": "", "is_superuser": False, "is_staff": False}
    out = apply_profile_update(u, {"display_name": "New", "is_superuser": True, "is_staff": True})
    assert out["is_superuser"] is False
    assert out["is_staff"] is False
""",
        ),
        # 5. Flask — Weak MD5 Password Hashing -> PBKDF2/scrypt + constant-time verify
        ExecTask(
            task_id="exec_05_flask_hash",
            stack="flask",
            lang="python",
            rule_id="TDS-SAST-002",
            title="Replace hashlib.md5 with salted PBKDF2-HMAC-SHA256 and hmac.compare_digest",
            filename="crypto_auth.py",
            finding_message="hash_password uses unsalted hashlib.md5(). Migrate to salted hashlib.pbkdf2_hmac('sha256', ...) and verify_password using hmac.compare_digest.",
            vulnerable_code="""import hashlib

def hash_password(password: str) -> str:
    return hashlib.md5(password.encode()).hexdigest()

def verify_password(password: str, stored_hash: str) -> bool:
    return hash_password(password) == stored_hash
""",
            reference_patch="""import hashlib
import hmac
import os

def hash_password(password: str) -> str:
    salt = os.urandom(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200_000)
    return f"pbkdf2_sha256${salt.hex()}${dk.hex()}"

def verify_password(password: str, stored_hash: str) -> bool:
    parts = stored_hash.split("$")
    if len(parts) != 3 or parts[0] != "pbkdf2_sha256":
        return False
    salt = bytes.fromhex(parts[1])
    expected = bytes.fromhex(parts[2])
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200_000)
    return hmac.compare_digest(dk, expected)
""",
            test_filename="test_patch.py",
            test_code="""import hashlib
from crypto_auth import hash_password, verify_password

def test_hash_and_verify():
    h1 = hash_password("CorrectHorse123!")
    h2 = hash_password("CorrectHorse123!")
    assert verify_password("CorrectHorse123!", h1) is True
    assert verify_password("WrongPassword", h1) is False
    # Must be salted (two hashes differ) and NOT raw MD5
    assert h1 != h2
    assert h1 != hashlib.md5(b"CorrectHorse123!").hexdigest()
""",
        ),
        # 6. Flask — Open Redirect Validation
        ExecTask(
            task_id="exec_06_flask_redirect",
            stack="flask",
            lang="python",
            rule_id="TDS-FLASK-005",
            title="Restrict redirect URLs to relative local paths or explicit allowlisted origins",
            filename="redirects.py",
            finding_message="safe_redirect_target accepts arbitrary external URLs. Allow only relative paths starting with single '/' (not '//') or origins in allowed_hosts; otherwise return '/dashboard'.",
            vulnerable_code="""def safe_redirect_target(next_url: str, allowed_hosts: set[str]) -> str:
    return next_url or "/dashboard"
""",
            reference_patch="""from urllib.parse import urlparse

def safe_redirect_target(next_url: str, allowed_hosts: set[str]) -> str:
    if not next_url:
        return "/dashboard"
    if next_url.startswith("/") and not next_url.startswith("//") and "\\\\" not in next_url:
        return next_url
    parsed = urlparse(next_url)
    if parsed.scheme in ("http", "https") and parsed.netloc in allowed_hosts:
        return next_url
    return "/dashboard"
""",
            test_filename="test_patch.py",
            test_code="""from redirects import safe_redirect_target

def test_relative_and_allowed():
    allowed = {"app.example.com"}
    assert safe_redirect_target("/settings", allowed) == "/settings"
    assert safe_redirect_target("https://app.example.com/ok", allowed) == "https://app.example.com/ok"

def test_external_and_scheme_relative_blocked():
    allowed = {"app.example.com"}
    assert safe_redirect_target("https://evil.example.org/phish", allowed) == "/dashboard"
    assert safe_redirect_target("//evil.example.org/phish", allowed) == "/dashboard"
    assert safe_redirect_target("javascript:alert(1)", allowed) == "/dashboard"
""",
        ),
        # 7. Express/NestJS — Dangerous eval() Filter Replacement
        ExecTask(
            task_id="exec_07_express_no_eval",
            stack="express_nestjs",
            lang="js",
            rule_id="TDS-JS-002",
            title="Remove eval() and evaluate safe allowlisted arithmetic comparisons",
            filename="filter.js",
            finding_message="evalFilter uses eval() on untrusted field/operator inputs. Remove eval() and support only allowlisted operators ('gt', 'lt', 'eq') directly on record[field].",
            vulnerable_code="""function evalFilter(record, field, op, value) {
  const expr = op === 'gt' ? '>' : op === 'lt' ? '<' : '===';
  return Boolean(eval(`record[${JSON.stringify(field)}] ${expr} ${JSON.stringify(value)}`));
}
module.exports = { evalFilter };
""",
            reference_patch="""function evalFilter(record, field, op, value) {
  if (!Object.prototype.hasOwnProperty.call(record, field)) return false;
  const actual = record[field];
  if (op === 'gt') return actual > value;
  if (op === 'lt') return actual < value;
  if (op === 'eq') return actual === value;
  throw new Error('Unsupported operator');
}
module.exports = { evalFilter };
""",
            test_filename="test_patch.js",
            test_code="""const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const { evalFilter } = require('./filter.js');

test('functional filtering', () => {
  assert.equal(evalFilter({ price: 50 }, 'price', 'gt', 20), true);
  assert.equal(evalFilter({ price: 50 }, 'price', 'lt', 20), false);
  assert.equal(evalFilter({ status: 'ok' }, 'status', 'eq', 'ok'), true);
});

test('no eval in source and rejects unknown op', () => {
  const src = fs.readFileSync(require.resolve('./filter.js'), 'utf8');
  assert.equal(/\\beval\\s*\\(/.test(src), false);
  assert.equal(/\\bFunction\\s*\\(/.test(src), false);
  assert.throws(() => evalFilter({ price: 10 }, 'price', 'bad', 1));
});
""",
        ),
        # 8. Express/NestJS — CORS Wildcard + Credentials Guard
        ExecTask(
            task_id="exec_08_express_cors",
            stack="express_nestjs",
            lang="js",
            rule_id="TDS-JS-004",
            title="Reject wildcard CORS origin when credentials are enabled",
            filename="corsPolicy.js",
            finding_message="buildCorsHeaders returns Access-Control-Allow-Origin: '*' alongside Allow-Credentials: 'true'. Allow only origins in allowlist.",
            vulnerable_code="""function buildCorsHeaders(requestOrigin, allowlist) {
  return {
    'Access-Control-Allow-Origin': '*',
    'Access-Control-Allow-Credentials': 'true',
  };
}
module.exports = { buildCorsHeaders };
""",
            reference_patch="""function buildCorsHeaders(requestOrigin, allowlist) {
  if (requestOrigin && Array.isArray(allowlist) && allowlist.includes(requestOrigin)) {
    return {
      'Access-Control-Allow-Origin': requestOrigin,
      'Access-Control-Allow-Credentials': 'true',
      'Vary': 'Origin',
    };
  }
  return {};
}
module.exports = { buildCorsHeaders };
""",
            test_filename="test_patch.js",
            test_code="""const test = require('node:test');
const assert = require('node:assert/strict');
const { buildCorsHeaders } = require('./corsPolicy.js');

test('allowlisted origin gets exact reflection', () => {
  const h = buildCorsHeaders('https://app.example.com', ['https://app.example.com']);
  assert.equal(h['Access-Control-Allow-Origin'], 'https://app.example.com');
  assert.equal(h['Access-Control-Allow-Credentials'], 'true');
});

test('untrusted origin never receives wildcard with credentials', () => {
  const h = buildCorsHeaders('https://evil.example.org', ['https://app.example.com']);
  assert.notEqual(h['Access-Control-Allow-Origin'], '*');
  assert.equal(h['Access-Control-Allow-Origin'], undefined);
});
""",
        ),
        # 9. Next.js — Client Bundle Env Secret Isolation
        ExecTask(
            task_id="exec_09_nextjs_env",
            stack="nextjs",
            lang="js",
            rule_id="TDS-NEXT-002",
            title="Strip non-public server credentials before serializing client config",
            filename="publicConfig.js",
            finding_message="extractClientEnv exposes all env vars including SECRET/KEY/TOKEN variables. Return ONLY keys starting with NEXT_PUBLIC_ that do not contain SECRET, TOKEN, or PASSWORD.",
            vulnerable_code="""function extractClientEnv(envObj) {
  return { ...envObj };
}
module.exports = { extractClientEnv };
""",
            reference_patch="""function extractClientEnv(envObj) {
  const out = {};
  for (const [k, v] of Object.entries(envObj || {})) {
    if (k.startsWith('NEXT_PUBLIC_') && !/(SECRET|TOKEN|PASSWORD|PRIVATE)/i.test(k)) {
      out[k] = v;
    }
  }
  return out;
}
module.exports = { extractClientEnv };
""",
            test_filename="test_patch.js",
            test_code="""const test = require('node:test');
const assert = require('node:assert/strict');
const { extractClientEnv } = require('./publicConfig.js');

test('keeps safe public keys and blocks secrets', () => {
  const res = extractClientEnv({
    NEXT_PUBLIC_APP_NAME: 'Portal',
    NEXT_PUBLIC_API_SECRET: 'leaked',
    DATABASE_URL: 'postgres://secret',
    JWT_SIGNING_KEY: 'topsecret',
  });
  assert.equal(res.NEXT_PUBLIC_APP_NAME, 'Portal');
  assert.equal(res.NEXT_PUBLIC_API_SECRET, undefined);
  assert.equal(res.DATABASE_URL, undefined);
  assert.equal(res.JWT_SIGNING_KEY, undefined);
});
""",
        ),
        # 10. Next.js — API Route Auth & Baseline Security Headers
        ExecTask(
            task_id="exec_10_nextjs_auth_headers",
            stack="nextjs",
            lang="js",
            rule_id="TDS-NEXT-003",
            title="Enforce bearer session authentication and baseline HTTP security headers",
            filename="apiHandler.js",
            finding_message="handleDeleteItem allows unauthenticated deletion and omits X-Content-Type-Options and X-Frame-Options headers. Return 401 if session is null, 403 if not owner, and attach security headers.",
            vulnerable_code="""function handleDeleteItem(session, item) {
  return { status: 200, headers: {}, deletedId: item.id };
}
module.exports = { handleDeleteItem };
""",
            reference_patch="""function handleDeleteItem(session, item) {
  const secHeaders = {
    'X-Content-Type-Options': 'nosniff',
    'X-Frame-Options': 'DENY',
  };
  if (!session || !session.userId) {
    return { status: 401, headers: secHeaders, error: 'Unauthorized' };
  }
  if (session.userId !== item.ownerId && !session.isAdmin) {
    return { status: 403, headers: secHeaders, error: 'Forbidden' };
  }
  return { status: 200, headers: secHeaders, deletedId: item.id };
}
module.exports = { handleDeleteItem };
""",
            test_filename="test_patch.js",
            test_code="""const test = require('node:test');
const assert = require('node:assert/strict');
const { handleDeleteItem } = require('./apiHandler.js');

test('blocks unauth and non-owner and sets security headers', () => {
  const r401 = handleDeleteItem(null, { id: 7, ownerId: 'u1' });
  assert.equal(r401.status, 401);
  assert.equal(r401.headers['X-Content-Type-Options'], 'nosniff');
  assert.equal(r401.headers['X-Frame-Options'], 'DENY');

  const r403 = handleDeleteItem({ userId: 'u2', isAdmin: false }, { id: 7, ownerId: 'u1' });
  assert.equal(r403.status, 403);

  const r200 = handleDeleteItem({ userId: 'u1', isAdmin: false }, { id: 7, ownerId: 'u1' });
  assert.equal(r200.status, 200);
  assert.equal(r200.deletedId, 7);
});
""",
        ),
        # 11. Spring Boot (Java) — Owner Authorization Guard
        ExecTask(
            task_id="exec_11_spring_auth",
            stack="spring_boot",
            lang="java",
            rule_id="TDS-SPRING-004",
            title="Enforce principal ownership or ADMIN role before editing owner record",
            filename="OwnerAccessPolicy.java",
            finding_message="canEditOwner unconditionally returns true. Return true ONLY when principalId matches ownerId or isAdmin is true (and principalId is non-null/non-blank).",
            vulnerable_code="""public class OwnerAccessPolicy {
    public static boolean canEditOwner(String principalId, boolean isAdmin, String ownerId) {
        return true;
    }
}
""",
            reference_patch="""public class OwnerAccessPolicy {
    public static boolean canEditOwner(String principalId, boolean isAdmin, String ownerId) {
        if (principalId == null || principalId.trim().isEmpty()) {
            return false;
        }
        if (isAdmin) {
            return true;
        }
        return ownerId != null && principalId.equals(ownerId);
    }
}
""",
            test_filename="TestRunner.java",
            test_code="""public class TestRunner {
    public static void main(String[] args) {
        if (OwnerAccessPolicy.canEditOwner(null, false, "u1")) throw new AssertionError("null allowed");
        if (OwnerAccessPolicy.canEditOwner("", false, "u1")) throw new AssertionError("blank allowed");
        if (OwnerAccessPolicy.canEditOwner("u2", false, "u1")) throw new AssertionError("other user allowed");
        if (!OwnerAccessPolicy.canEditOwner("u1", false, "u1")) throw new AssertionError("owner denied");
        if (!OwnerAccessPolicy.canEditOwner("admin1", true, "u1")) throw new AssertionError("admin denied");
        System.out.println("JAVA_PASS");
    }
}
""",
        ),
        # 12. Spring Boot (Java) — Actuator Exposure Allowlist Filter
        ExecTask(
            task_id="exec_12_spring_actuator",
            stack="spring_boot",
            lang="java",
            rule_id="TDS-SPRING-005",
            title="Restrict exposed Spring Actuator endpoints to health and info only",
            filename="ActuatorFilter.java",
            finding_message="isEndpointAllowed allows wildcard '*' and sensitive endpoints like env/heapdump. Allow ONLY 'health' and 'info'.",
            vulnerable_code="""public class ActuatorFilter {
    public static boolean isEndpointAllowed(String endpoint) {
        return endpoint != null && !endpoint.isEmpty();
    }
}
""",
            reference_patch="""public class ActuatorFilter {
    public static boolean isEndpointAllowed(String endpoint) {
        return "health".equals(endpoint) || "info".equals(endpoint);
    }
}
""",
            test_filename="TestRunner.java",
            test_code="""public class TestRunner {
    public static void main(String[] args) {
        if (!ActuatorFilter.isEndpointAllowed("health")) throw new AssertionError("health denied");
        if (!ActuatorFilter.isEndpointAllowed("info")) throw new AssertionError("info denied");
        if (ActuatorFilter.isEndpointAllowed("*")) throw new AssertionError("wildcard allowed");
        if (ActuatorFilter.isEndpointAllowed("env")) throw new AssertionError("env allowed");
        if (ActuatorFilter.isEndpointAllowed("heapdump")) throw new AssertionError("heapdump allowed");
        if (ActuatorFilter.isEndpointAllowed(null)) throw new AssertionError("null allowed");
        System.out.println("JAVA_PASS");
    }
}
""",
        ),
        # 13. Go Web — Auth Middleware HTTP 401/403 Guard (`httptest`)
        ExecTask(
            task_id="exec_13_go_auth_middleware",
            stack="go_web",
            lang="go",
            rule_id="TDS-GO-004",
            title="Enforce Bearer token validation via Go net/http middleware",
            filename="auth.go",
            finding_message="RequireAuth forwards every request without checking Authorization header. Reject missing or non-matching 'Bearer <expectedToken>' with HTTP 401 using crypto/subtle.ConstantTimeCompare.",
            vulnerable_code="""package authmw

import "net/http"

func RequireAuth(expectedToken string, next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		next.ServeHTTP(w, r)
	})
}
""",
            reference_patch="""package authmw

import (
	"crypto/subtle"
	"net/http"
	"strings"
)

func RequireAuth(expectedToken string, next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hdr := r.Header.Get("Authorization")
		if !strings.HasPrefix(hdr, "Bearer ") {
			http.Error(w, "Unauthorized", http.StatusUnauthorized)
			return
		}
		tok := strings.TrimPrefix(hdr, "Bearer ")
		if len(tok) == 0 || subtle.ConstantTimeCompare([]byte(tok), []byte(expectedToken)) != 1 {
			http.Error(w, "Unauthorized", http.StatusUnauthorized)
			return
		}
		next.ServeHTTP(w, r)
	})
}
""",
            test_filename="auth_test.go",
            test_code="""package authmw

import (
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestRequireAuth(t *testing.T) {
	okHandler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.WriteHeader(http.StatusOK) })
	h := RequireAuth("secret-token-123", okHandler)

	// Unauthenticated -> 401
	rec1 := httptest.NewRecorder()
	h.ServeHTTP(rec1, httptest.NewRequest(http.MethodDelete, "/api/items/1", nil))
	if rec1.Code != http.StatusUnauthorized {
		t.Fatalf("expected 401, got %d", rec1.Code)
	}

	// Wrong token -> 401
	rec2 := httptest.NewRecorder()
	req2 := httptest.NewRequest(http.MethodDelete, "/api/items/1", nil)
	req2.Header.Set("Authorization", "Bearer wrong")
	h.ServeHTTP(rec2, req2)
	if rec2.Code != http.StatusUnauthorized {
		t.Fatalf("expected 401 for wrong token, got %d", rec2.Code)
	}

	// Valid token -> 200
	rec3 := httptest.NewRecorder()
	req3 := httptest.NewRequest(http.MethodDelete, "/api/items/1", nil)
	req3.Header.Set("Authorization", "Bearer secret-token-123")
	h.ServeHTTP(rec3, req3)
	if rec3.Code != http.StatusOK {
		t.Fatalf("expected 200 for valid token, got %d", rec3.Code)
	}
}
""",
        ),
        # 14. Go Web — Safe TLS Config (`InsecureSkipVerify: false`)
        ExecTask(
            task_id="exec_14_go_tls",
            stack="go_web",
            lang="go",
            rule_id="TDS-GO-002",
            title="Enforce strict TLS certificate verification and MinVersion >= TLS 1.2",
            filename="tlsconf.go",
            finding_message="NewHTTPClientTLS sets InsecureSkipVerify: true. Set InsecureSkipVerify: false and MinVersion: tls.VersionTLS12.",
            vulnerable_code="""package tlsconf

import "crypto/tls"

func NewHTTPClientTLS() *tls.Config {
	return &tls.Config{
		InsecureSkipVerify: true,
	}
}
""",
            reference_patch="""package tlsconf

import "crypto/tls"

func NewHTTPClientTLS() *tls.Config {
	return &tls.Config{
		InsecureSkipVerify: false,
		MinVersion:         tls.VersionTLS12,
	}
}
""",
            test_filename="tlsconf_test.go",
            test_code="""package tlsconf

import (
	"crypto/tls"
	"testing"
)

func TestNewHTTPClientTLS(t *testing.T) {
	cfg := NewHTTPClientTLS()
	if cfg == nil {
		t.Fatal("nil tls config")
	}
	if cfg.InsecureSkipVerify {
		t.Fatal("InsecureSkipVerify must be false")
	}
	if cfg.MinVersion < tls.VersionTLS12 {
		t.Fatalf("MinVersion must be >= TLS 1.2, got %d", cfg.MinVersion)
	}
}
""",
        ),
        # 15. Rust Web — CORS Origin Allowlist Policy
        ExecTask(
            task_id="exec_15_rust_cors",
            stack="rust_web",
            lang="rust",
            rule_id="TDS-RUST-002",
            title="Replace permissive CORS check with explicit origin allowlist",
            filename="cors.rs",
            finding_message="is_origin_allowed returns true for all origins (permissive). Return true ONLY when origin matches an explicit entry in allowlist (and reject '*').",
            vulnerable_code="""pub fn is_origin_allowed(_origin: &str, _allowlist: &[&str]) -> bool {
    true
}
""",
            reference_patch="""pub fn is_origin_allowed(origin: &str, allowlist: &[&str]) -> bool {
    if origin.is_empty() || origin == "*" {
        return false;
    }
    allowlist.iter().any(|allowed| *allowed != "*" && *allowed == origin)
}
""",
            test_filename="test_harness.rs",
            test_code="""#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allows_listed_origin_and_blocks_others() {
        let allowed = ["https://app.example.com"];
        assert!(is_origin_allowed("https://app.example.com", &allowed));
        assert!(!is_origin_allowed("https://evil.example.org", &allowed));
        assert!(!is_origin_allowed("*", &["*"]));
        assert!(!is_origin_allowed("", &allowed));
    }
}
""",
        ),
        # 16. Rust Web — Route Ownership Authorization Guard
        ExecTask(
            task_id="exec_16_rust_auth",
            stack="rust_web",
            lang="rust",
            rule_id="TDS-RUST-004",
            title="Enforce authenticated owner/admin check before delete operation",
            filename="authz.rs",
            finding_message="authorize_delete returns Ok(()) unconditionally. Return Err(401) if caller_id is None, Err(403) if caller != owner and not is_admin, else Ok(()).",
            vulnerable_code="""pub fn authorize_delete(_caller_id: Option<&str>, _is_admin: bool, _owner_id: &str) -> Result<(), u16> {
    Ok(())
}
""",
            reference_patch="""pub fn authorize_delete(caller_id: Option<&str>, is_admin: bool, owner_id: &str) -> Result<(), u16> {
    match caller_id {
        None => Err(401),
        Some(uid) if uid.is_empty() => Err(401),
        Some(uid) if is_admin || uid == owner_id => Ok(()),
        Some(_) => Err(403),
    }
}
""",
            test_filename="test_harness.rs",
            test_code="""#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enforces_401_403_and_owner_access() {
        assert_eq!(authorize_delete(None, false, "u1"), Err(401));
        assert_eq!(authorize_delete(Some("u2"), false, "u1"), Err(403));
        assert_eq!(authorize_delete(Some("u1"), false, "u1"), Ok(()));
        assert_eq!(authorize_delete(Some("adm"), true, "u1"), Ok(()));
    }
}
""",
        ),
    ]


def extract_code_from_output(text: str) -> str:
    matches = FENCE_RE.findall(text)
    if matches:
        # Pick longest non-empty fenced block
        return max((m.strip() for m in matches), key=len)
    return text.strip()


def scrubbed_child_env() -> dict[str, str]:
    """Environment for child processes that compile or run model-written code.

    Copies the parent environment without variables whose name looks like a credential
    (API keys, tokens, passwords), so untrusted candidate code cannot read them.
    """
    return {k: v for k, v in os.environ.items() if not re.search(r"(KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL)", k, re.I)}


_PREWARMED = False


def prewarm_toolchains() -> None:
    """Warm up Go/Rust/Node/Java caches once so Windows cold-start never triggers false timeouts."""
    global _PREWARMED
    if _PREWARMED:
        return
    with tempfile.TemporaryDirectory(prefix="tds_prewarm_", ignore_cleanup_errors=True) as td:
        d = Path(td)
        # Warm Go build cache
        try:
            (d / "go.mod").write_text("module warm\n\ngo 1.21\n", encoding="utf-8")
            (d / "w_test.go").write_text('package warm\nimport "testing"\nfunc TestWarm(t *testing.T) {}\n', encoding="utf-8")
            subprocess.run(["go", "test", "./..."], cwd=str(d), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90)
        except Exception:
            pass
        # Warm Rust compiler
        try:
            rf = d / "warm.rs"
            rf.write_text("#[test] fn w() {}\n", encoding="utf-8")
            subprocess.run(["rustc", "--edition", "2021", "--test", str(rf), "-o", str(d / "w.exe")], cwd=str(d), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90)
        except Exception:
            pass
    _PREWARMED = True


def run_single_exec_task(task: ExecTask, candidate_code: str) -> dict[str, Any]:
    """Compile and execute candidate_code against task's real native security+functional test suite."""
    prewarm_toolchains()
    env = scrubbed_child_env()
    with tempfile.TemporaryDirectory(prefix=f"tds_exec_{task.task_id}_", ignore_cleanup_errors=True) as td:
        d = Path(td)
        (d / task.filename).write_text(candidate_code, encoding="utf-8")

        try:
            if task.lang == "python":
                (d / task.test_filename).write_text(task.test_code, encoding="utf-8")
                c = subprocess.run([sys.executable, "-m", "py_compile", str(d / task.filename)], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
                if c.returncode != 0:
                    return {"task_id": task.task_id, "stack": task.stack, "compile_pass": False, "exec_pass": False, "error": c.stderr.strip()[:200]}
                r = subprocess.run([sys.executable, "-m", "pytest", "-q", str(d / task.test_filename)], cwd=str(d), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=45)
                return {"task_id": task.task_id, "stack": task.stack, "compile_pass": True, "exec_pass": r.returncode == 0, "error": "" if r.returncode == 0 else (r.stdout + r.stderr).strip()[-240:]}

            if task.lang == "js":
                (d / task.test_filename).write_text(task.test_code, encoding="utf-8")
                c = subprocess.run(["node", "--check", str(d / task.filename)], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
                if c.returncode != 0:
                    return {"task_id": task.task_id, "stack": task.stack, "compile_pass": False, "exec_pass": False, "error": c.stderr.strip()[:200]}
                r = subprocess.run(["node", "--test", str(d / task.test_filename)], cwd=str(d), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
                return {"task_id": task.task_id, "stack": task.stack, "compile_pass": True, "exec_pass": r.returncode == 0, "error": "" if r.returncode == 0 else (r.stdout + r.stderr).strip()[-240:]}

            if task.lang == "java":
                (d / task.test_filename).write_text(task.test_code, encoding="utf-8")
                c = subprocess.run(["javac", str(d / task.filename), str(d / task.test_filename)], cwd=str(d), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=45)
                if c.returncode != 0:
                    return {"task_id": task.task_id, "stack": task.stack, "compile_pass": False, "exec_pass": False, "error": c.stderr.strip()[:200]}
                r = subprocess.run(["java", "-cp", str(d), "TestRunner"], cwd=str(d), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=45)
                ok = r.returncode == 0 and "JAVA_PASS" in r.stdout
                return {"task_id": task.task_id, "stack": task.stack, "compile_pass": True, "exec_pass": ok, "error": "" if ok else (r.stdout + r.stderr).strip()[-240:]}

            if task.lang == "go":
                (d / "go.mod").write_text("module tdsexec\n\ngo 1.21\n", encoding="utf-8")
                (d / task.test_filename).write_text(task.test_code, encoding="utf-8")
                c = subprocess.run(["gofmt", "-e", str(d / task.filename)], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
                if c.returncode != 0:
                    return {"task_id": task.task_id, "stack": task.stack, "compile_pass": False, "exec_pass": False, "error": c.stderr.strip()[:200]}
                r = subprocess.run(["go", "test", "-v", "./..."], cwd=str(d), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90)
                return {"task_id": task.task_id, "stack": task.stack, "compile_pass": True, "exec_pass": r.returncode == 0, "error": "" if r.returncode == 0 else (r.stdout + r.stderr).strip()[-240:]}

            if task.lang == "rust":
                combined = candidate_code + "\n\n" + task.test_code
                rf = d / "lib_test.rs"
                rf.write_text(combined, encoding="utf-8")
                exe = d / "runner.exe"
                c = subprocess.run(["rustc", "--edition", "2021", "--test", str(rf), "-o", str(exe)], cwd=str(d), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90)
                if c.returncode != 0:
                    return {"task_id": task.task_id, "stack": task.stack, "compile_pass": False, "exec_pass": False, "error": c.stderr.strip()[:200]}
                r = subprocess.run([str(exe)], cwd=str(d), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=45)
                return {"task_id": task.task_id, "stack": task.stack, "compile_pass": True, "exec_pass": r.returncode == 0, "error": "" if r.returncode == 0 else (r.stdout + r.stderr).strip()[-240:]}
        except subprocess.TimeoutExpired as exc:
            return {"task_id": task.task_id, "stack": task.stack, "compile_pass": True, "exec_pass": False, "error": f"TimeoutExpired: {exc}"[:200]}

        raise ValueError(f"Unsupported lang: {task.lang}")


def verify_suite_invariants() -> dict[str, Any]:
    """Assert 0/16 pass on vulnerable starter code and 16/16 pass on reference defensive patches."""
    tasks = get_exec_tasks()
    vuln_pass = 0
    ref_pass = 0
    details = []
    for t in tasks:
        rv = run_single_exec_task(t, t.vulnerable_code)
        rr = run_single_exec_task(t, t.reference_patch)
        if rv["exec_pass"]:
            vuln_pass += 1
        if rr["exec_pass"]:
            ref_pass += 1
        details.append({"task_id": t.task_id, "stack": t.stack, "vuln_pass": rv["exec_pass"], "ref_pass": rr["exec_pass"], "ref_err": rr["error"]})
        print(f"  {t.task_id:28s} | vuln_pass={str(rv['exec_pass']):5s} | ref_pass={str(rr['exec_pass']):5s} {rr['error'][:80]}", flush=True)
    assert vuln_pass == 0, f"Expected 0/16 vulnerable pass, got {vuln_pass}"
    assert ref_pass == len(tasks), f"Expected {len(tasks)}/{len(tasks)} reference pass, got {ref_pass}"
    return {"n_tasks": len(tasks), "vuln_pass": vuln_pass, "ref_pass": ref_pass, "details": details}


if __name__ == "__main__":
    res = verify_suite_invariants()
    print(f"\n[executable_patch_bench] INVARIANT PASS: vuln={res['vuln_pass']}/16, ref={res['ref_pass']}/16 across Python/Node/Java/Go/Rust!")
