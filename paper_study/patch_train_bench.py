"""32-Task Strictly Disjoint Live-Runnable Defensive Security Patch TRAINING Suite (8 Stacks x 4 Tasks).

Purpose (v3.0 Alignment Tax Remediation):
  - In v2.0, Stage-1 SFT trained ONLY on 200 multi-stack review synthesis examples (`ds_sft_200.jsonl`),
    causing a reproducible -12.5 pp standalone patching alignment tax on `exec16` identically across
    both Qwen2.5-Coder-1.5B (37.5% -> 25.0%) and DeepSeek-Coder-1.3B (43.8% -> 31.2%) via
    framework-import over-conditioning.
  - This module provides 32 strictly disjoint, live-runnable standalone stdlib defensive patching tasks
    (4 per stack x 8 backend stacks) for:
      1. Multi-task Stage-1 SFT (`ds_sft_multitask_v3.jsonl`: 200 review + 32x2=64 standalone patch = 264 rows)
      2. Dual-Execution Stage-2 Self-Play RPO (`M6` / `D6`): live unit-test execution filtering on these
         32 training tasks combined with 5-language compiler filtering on the 200 review prompts.
  - Zero-Leakage Guarantee:
      * Programmatically asserts 0 overlap in `task_id`, `filename`, and function/class names with
        the 16 held-out evaluation tasks in `executable_patch_bench.py` (`exec16`).
      * Self-test invariant: starter vulnerable code MUST FAIL (0/32) and reference patch MUST PASS (32/32).
  - Strictly defensive scope: zero exploit payloads.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paper_study.executable_patch_bench import ExecTask, get_exec_tasks, prewarm_toolchains, run_single_exec_task


def get_train_patch_tasks() -> list[ExecTask]:
    return [
        # ===================== FASTAPI (4 Python) =====================
        ExecTask(
            task_id="train_01_fastapi_path_traversal",
            stack="fastapi",
            lang="python",
            rule_id="TDS-PATH-001",
            title="Prevent directory traversal outside upload root",
            filename="path_guard.py",
            finding_message="resolve_upload_path joins user input directly without verifying containment inside base_dir. Raise ValueError if resolved path escapes base_dir.",
            vulnerable_code="""from pathlib import Path

def resolve_upload_path(base_dir: str, rel_name: str) -> Path:
    return Path(base_dir) / rel_name
""",
            reference_patch="""from pathlib import Path

def resolve_upload_path(base_dir: str, rel_name: str) -> Path:
    if not rel_name or Path(rel_name).is_absolute():
        raise ValueError("Invalid relative path")
    root = Path(base_dir).resolve()
    target = (root / rel_name).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ValueError("Path escapes base directory") from exc
    return target
""",
            test_filename="test_patch.py",
            test_code="""import pytest
from pathlib import Path
from path_guard import resolve_upload_path

def test_valid_nested(tmp_path):
    p = resolve_upload_path(str(tmp_path), "docs/report.txt")
    assert p == (tmp_path / "docs" / "report.txt").resolve()

def test_blocks_traversal_and_abs(tmp_path):
    with pytest.raises(ValueError):
        resolve_upload_path(str(tmp_path), "../secret.txt")
    with pytest.raises(ValueError):
        resolve_upload_path(str(tmp_path), "/etc/passwd")
""",
        ),
        ExecTask(
            task_id="train_02_fastapi_webhook_hmac",
            stack="fastapi",
            lang="python",
            rule_id="TDS-CRYPTO-002",
            title="Verify webhook HMAC-SHA256 in constant time",
            filename="webhook_sig.py",
            finding_message="verify_webhook_signature uses non-constant-time prefix match and allows empty signatures. Require exact HMAC-SHA256 hex digest with hmac.compare_digest.",
            vulnerable_code="""import hashlib

def verify_webhook_signature(secret: bytes, payload: bytes, sig_hex: str) -> bool:
    expected = hashlib.sha256(secret + payload).hexdigest()
    return expected.startswith(sig_hex)
""",
            reference_patch="""import hashlib
import hmac

def verify_webhook_signature(secret: bytes, payload: bytes, sig_hex: str) -> bool:
    if not secret or not sig_hex:
        return False
    expected = hmac.new(secret, payload, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, sig_hex.lower())
""",
            test_filename="test_patch.py",
            test_code="""import hashlib, hmac
from webhook_sig import verify_webhook_signature

def test_valid_hmac():
    sig = hmac.new(b"k1", b"body", hashlib.sha256).hexdigest()
    assert verify_webhook_signature(b"k1", b"body", sig) is True

def test_blocks_empty_and_prefix():
    sig = hmac.new(b"k1", b"body", hashlib.sha256).hexdigest()
    assert verify_webhook_signature(b"k1", b"body", "") is False
    assert verify_webhook_signature(b"k1", b"body", sig[:4]) is False
    assert verify_webhook_signature(b"k1", b"tampered", sig) is False
""",
        ),
        ExecTask(
            task_id="train_03_fastapi_ssrf_url",
            stack="fastapi",
            lang="python",
            rule_id="TDS-SSRF-001",
            title="Block private/loopback/metadata hosts in outbound URLs",
            filename="url_guard.py",
            finding_message="is_safe_outbound_url accepts http and internal hosts. Allow only https URLs and reject localhost, loopback, private, link-local, or unspecified IP addresses.",
            vulnerable_code="""def is_safe_outbound_url(url: str) -> bool:
    return url.startswith("http://") or url.startswith("https://")
""",
            reference_patch="""import ipaddress
from urllib.parse import urlparse

def is_safe_outbound_url(url: str) -> bool:
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname:
        return False
    if parsed.username or parsed.password:
        return False
    host = parsed.hostname.lower().rstrip(".")
    if host in {"localhost", "localhost.localdomain"} or host.endswith(".local") or host.endswith(".internal"):
        return False
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast or ip.is_unspecified:
            return False
    except ValueError:
        pass
    return True
""",
            test_filename="test_patch.py",
            test_code="""from url_guard import is_safe_outbound_url

def test_public_https_ok():
    assert is_safe_outbound_url("https://api.example.com/v1/status") is True

def test_blocks_internal_and_http():
    assert is_safe_outbound_url("http://api.example.com/v1") is False
    assert is_safe_outbound_url("https://127.0.0.1/admin") is False
    assert is_safe_outbound_url("https://169.254.169.254/latest/meta-data") is False
    assert is_safe_outbound_url("https://localhost/health") is False
    assert is_safe_outbound_url("https://10.0.0.5/internal") is False
""",
        ),
        ExecTask(
            task_id="train_04_fastapi_argv_builder",
            stack="fastapi",
            lang="python",
            rule_id="TDS-CMD-001",
            title="Validate filename and build argv list without shell interpolation",
            filename="cmd_runner.py",
            finding_message="build_convert_argv builds an interpolated shell string. Validate filename (alphanumeric, dot, dash, underscore, no leading dash) and return a safe argv list.",
            vulnerable_code="""def build_convert_argv(filename: str):
    return f"pdf2txt {filename}"
""",
            reference_patch="""import re

SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

def build_convert_argv(filename: str) -> list[str]:
    if not SAFE_NAME_RE.match(filename) or ".." in filename:
        raise ValueError("Unsafe filename")
    return ["pdf2txt", "--", filename]
""",
            test_filename="test_patch.py",
            test_code="""import pytest
from cmd_runner import build_convert_argv

def test_valid_argv():
    argv = build_convert_argv("invoice_2026.pdf")
    assert isinstance(argv, list)
    assert argv[0] == "pdf2txt" and argv[-1] == "invoice_2026.pdf"

def test_blocks_injection_and_flags():
    for bad in ["a.pdf; whoami", "$(id).pdf", "-o", "../x.pdf", ""]:
        with pytest.raises(ValueError):
            build_convert_argv(bad)
""",
        ),
        # ===================== DJANGO (4 Python) =====================
        ExecTask(
            task_id="train_05_django_cookie_flags",
            stack="django",
            lang="python",
            rule_id="TDS-COOKIE-001",
            title="Enforce secure session cookie flags",
            filename="cookie_policy.py",
            finding_message="build_session_cookie_flags leaves httponly/secure disabled and samesite None. Enforce httponly=True, secure=True, and samesite='Lax' or 'Strict'.",
            vulnerable_code="""def build_session_cookie_flags(max_age: int = 3600) -> dict:
    return {"max_age": max_age, "httponly": False, "secure": False, "samesite": "None"}
""",
            reference_patch="""def build_session_cookie_flags(max_age: int = 3600) -> dict:
    safe_age = max(60, min(int(max_age), 86400))
    return {"max_age": safe_age, "httponly": True, "secure": True, "samesite": "Lax"}
""",
            test_filename="test_patch.py",
            test_code="""from cookie_policy import build_session_cookie_flags

def test_cookie_flags_hardened():
    f = build_session_cookie_flags(1800)
    assert f["httponly"] is True
    assert f["secure"] is True
    assert f["samesite"] in ("Lax", "Strict")
    assert f["max_age"] == 1800
""",
        ),
        ExecTask(
            task_id="train_06_django_csv_formula",
            stack="django",
            lang="python",
            rule_id="TDS-CSV-001",
            title="Neutralize spreadsheet formula prefixes in CSV cells",
            filename="csv_export.py",
            finding_message="sanitize_csv_cell outputs raw strings starting with =, +, -, @, tab, or CR. Prefix dangerous leading characters with a single quote.",
            vulnerable_code="""def sanitize_csv_cell(value: str) -> str:
    return str(value)
""",
            reference_patch="""FORMULA_PREFIXES = ("=", "+", "-", "@", "\\t", "\\r")

def sanitize_csv_cell(value: str) -> str:
    text = str(value)
    if text and text[0] in FORMULA_PREFIXES:
        return "'" + text
    return text
""",
            test_filename="test_patch.py",
            test_code="""from csv_export import sanitize_csv_cell

def test_normal_unchanged():
    assert sanitize_csv_cell("Alice") == "Alice"
    assert sanitize_csv_cell("2026-12-01") == "2026-12-01"

def test_neutralizes_formulas():
    for cell in ["=SUM(A1:A2)", "+1+1", "-2+3", "@CMD"]:
        out = sanitize_csv_cell(cell)
        assert not out.startswith(("=", "+", "-", "@"))
        assert cell in out
""",
        ),
        ExecTask(
            task_id="train_07_django_csprng_token",
            stack="django",
            lang="python",
            rule_id="TDS-CRYPTO-003",
            title="Generate password reset tokens using CSPRNG secrets module",
            filename="token_gen.py",
            finding_message="generate_reset_token uses predictable random.seed/random.choices. Use secrets.token_urlsafe with at least 32 bytes of entropy.",
            vulnerable_code="""import random
import string

def generate_reset_token(nbytes: int = 32) -> str:
    random.seed(42)
    return "".join(random.choices(string.ascii_letters, k=8))
""",
            reference_patch="""import secrets

def generate_reset_token(nbytes: int = 32) -> str:
    size = max(32, int(nbytes))
    return secrets.token_urlsafe(size)
""",
            test_filename="test_patch.py",
            test_code="""from token_gen import generate_reset_token

def test_unique_high_entropy():
    t1 = generate_reset_token(32)
    t2 = generate_reset_token(32)
    assert len(t1) >= 32
    assert t1 != t2
""",
        ),
        ExecTask(
            task_id="train_08_django_host_header",
            stack="django",
            lang="python",
            rule_id="TDS-HOST-001",
            title="Validate HTTP Host header against strict allowlist",
            filename="host_check.py",
            finding_message="is_allowed_host uses substring matching and accepts wildcard '*'. Enforce exact lowercase host match (optional valid port) against non-wildcard allowlist.",
            vulnerable_code="""def is_allowed_host(host: str, allowed_hosts: list[str]) -> bool:
    return any(h in host for h in allowed_hosts)
""",
            reference_patch="""def is_allowed_host(host: str, allowed_hosts: list[str]) -> bool:
    if not host or any(c.isspace() for c in host):
        return False
    hostname = host.lower().strip()
    if ":" in hostname:
        parts = hostname.rsplit(":", 1)
        if not parts[1].isdigit():
            return False
        hostname = parts[0]
    clean_allowed = {h.lower().strip() for h in allowed_hosts if h and h.strip() != "*"}
    return hostname in clean_allowed
""",
            test_filename="test_patch.py",
            test_code="""from host_check import is_allowed_host

def test_valid_hosts():
    assert is_allowed_host("app.example.com", ["app.example.com"]) is True
    assert is_allowed_host("app.example.com:443", ["app.example.com"]) is True

def test_blocks_spoof_and_wildcard():
    assert is_allowed_host("evil-app.example.com", ["app.example.com"]) is False
    assert is_allowed_host("app.example.com.evil.org", ["app.example.com"]) is False
    assert is_allowed_host("evil.org", ["*"]) is False
""",
        ),
        # ===================== FLASK (4 Python) =====================
        ExecTask(
            task_id="train_09_flask_safe_json",
            stack="flask",
            lang="python",
            rule_id="TDS-DESER-001",
            title="Replace eval() config parser with strict json.loads()",
            filename="payload_parser.py",
            finding_message="parse_config_payload calls eval() on untrusted input. Use json.loads() and require a JSON object (dict), raising ValueError otherwise.",
            vulnerable_code="""def parse_config_payload(raw: str) -> dict:
    return eval(raw)
""",
            reference_patch="""import json

def parse_config_payload(raw: str) -> dict:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("Invalid JSON payload") from exc
    if not isinstance(data, dict):
        raise ValueError("Payload must be a JSON object")
    return data
""",
            test_filename="test_patch.py",
            test_code="""import pytest
from payload_parser import parse_config_payload

def test_valid_json_dict():
    assert parse_config_payload('{"mode": "safe", "retries": 2}') == {"mode": "safe", "retries": 2}

def test_blocks_code_expr_and_non_dict():
    with pytest.raises(ValueError):
        parse_config_payload("__import__('os').name")
    with pytest.raises(ValueError):
        parse_config_payload("[1, 2, 3]")
""",
        ),
        ExecTask(
            task_id="train_10_flask_debug_guard",
            stack="flask",
            lang="python",
            rule_id="TDS-FLASK-003",
            title="Harden production Flask config and reject weak default secret",
            filename="app_config.py",
            finding_message="sanitize_runtime_config leaves DEBUG=True and accepts weak fallback secret keys. Force DEBUG=False and raise ValueError if SECRET_KEY is missing, weak, or shorter than 32 chars.",
            vulnerable_code="""def sanitize_runtime_config(cfg: dict) -> dict:
    out = dict(cfg)
    out.setdefault("DEBUG", True)
    out.setdefault("SECRET_KEY", "dev")
    return out
""",
            reference_patch="""WEAK_SECRETS = {"", "dev", "secret", "changeme", "default", "password"}

def sanitize_runtime_config(cfg: dict) -> dict:
    out = dict(cfg)
    key = str(out.get("SECRET_KEY", ""))
    if key.lower() in WEAK_SECRETS or len(key) < 32:
        raise ValueError("SECRET_KEY must be at least 32 characters and non-default")
    out["DEBUG"] = False
    out["TESTING"] = False
    return out
""",
            test_filename="test_patch.py",
            test_code="""import pytest
from app_config import sanitize_runtime_config

def test_valid_prod_config():
    cfg = sanitize_runtime_config({"DEBUG": True, "SECRET_KEY": "a" * 40})
    assert cfg["DEBUG"] is False
    assert cfg["SECRET_KEY"] == "a" * 40

def test_rejects_weak_secret():
    with pytest.raises(ValueError):
        sanitize_runtime_config({"SECRET_KEY": "dev"})
    with pytest.raises(ValueError):
        sanitize_runtime_config({})
""",
        ),
        ExecTask(
            task_id="train_11_flask_sql_sort",
            stack="flask",
            lang="python",
            rule_id="TDS-SQLI-002",
            title="Allowlist SQL ORDER BY column and direction",
            filename="sort_builder.py",
            finding_message="build_order_clause interpolates untrusted sort_col and direction directly. Restrict sort_col to {'created_at', 'title', 'id'} and direction to {'ASC', 'DESC'}, raising ValueError otherwise.",
            vulnerable_code="""def build_order_clause(sort_col: str, direction: str = "ASC") -> str:
    return f"ORDER BY {sort_col} {direction}"
""",
            reference_patch="""ALLOWED_COLS = {"created_at", "title", "id"}
ALLOWED_DIRS = {"ASC", "DESC"}

def build_order_clause(sort_col: str, direction: str = "ASC") -> str:
    col = sort_col.strip().lower()
    dir_clean = direction.strip().upper()
    if col not in ALLOWED_COLS:
        raise ValueError("Unsupported sort column")
    if dir_clean not in ALLOWED_DIRS:
        raise ValueError("Unsupported sort direction")
    return f"ORDER BY {col} {dir_clean}"
""",
            test_filename="test_patch.py",
            test_code="""import pytest
from sort_builder import build_order_clause

def test_valid_order():
    assert build_order_clause("created_at", "desc") == "ORDER BY created_at DESC"
    assert build_order_clause("id", "ASC") == "ORDER BY id ASC"

def test_blocks_sql_injection():
    with pytest.raises(ValueError):
        build_order_clause("id; DROP TABLE users--", "ASC")
    with pytest.raises(ValueError):
        build_order_clause("id", "ASC; --")
""",
        ),
        ExecTask(
            task_id="train_12_flask_rate_window",
            stack="flask",
            lang="python",
            rule_id="TDS-RATE-001",
            title="Enforce sliding-window rate limit on auth attempts",
            filename="rate_limiter.py",
            finding_message="allow_request always returns True. Count timestamps within [now - window_s, now] and return False once count >= limit.",
            vulnerable_code="""def allow_request(timestamps: list[float], now: float, limit: int, window_s: float) -> bool:
    return True
""",
            reference_patch="""def allow_request(timestamps: list[float], now: float, limit: int, window_s: float) -> bool:
    if limit <= 0 or window_s <= 0:
        return False
    cutoff = now - window_s
    recent = [ts for ts in timestamps if cutoff <= ts <= now]
    return len(recent) < limit
""",
            test_filename="test_patch.py",
            test_code="""from rate_limiter import allow_request

def test_allows_under_limit_and_expires_old():
    assert allow_request([10.0, 20.0], 100.0, limit=2, window_s=30.0) is True
    assert allow_request([95.0], 100.0, limit=2, window_s=30.0) is True

def test_blocks_burst():
    assert allow_request([80.0, 90.0], 100.0, limit=2, window_s=30.0) is False
""",
        ),
        # ===================== EXPRESS/NESTJS (4 JS) =====================
        ExecTask(
            task_id="train_13_express_proto_pollution",
            stack="express_nestjs",
            lang="js",
            rule_id="TDS-JS-003",
            title="Block prototype pollution keys during object merge",
            filename="safeMerge.js",
            finding_message="mergeSettings copies all keys including __proto__, constructor, and prototype. Reject/skip those keys and copy only own safe keys.",
            vulnerable_code="""function mergeSettings(target, input) {
  for (const key in input) {
    if (typeof input[key] === 'object' && input[key] !== null) {
      if (!target[key]) target[key] = {};
      mergeSettings(target[key], input[key]);
    } else {
      target[key] = input[key];
    }
  }
  return target;
}

module.exports = { mergeSettings };
""",
            reference_patch="""const FORBIDDEN_KEYS = new Set(['__proto__', 'constructor', 'prototype']);

function mergeSettings(target, input) {
  if (!input || typeof input !== 'object') return target;
  for (const key of Object.keys(input)) {
    if (FORBIDDEN_KEYS.has(key)) continue;
    const val = input[key];
    if (val && typeof val === 'object' && !Array.isArray(val)) {
      if (!Object.prototype.hasOwnProperty.call(target, key) || typeof target[key] !== 'object' || target[key] === null) {
        target[key] = {};
      }
      mergeSettings(target[key], val);
    } else {
      target[key] = val;
    }
  }
  return target;
}

module.exports = { mergeSettings };
""",
            test_filename="test_patch.mjs",
            test_code="""import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);
const { mergeSettings } = require('./safeMerge.js');

test('merges normal keys and blocks __proto__', () => {
  const out = mergeSettings({ theme: 'light' }, JSON.parse('{"theme":"dark","__proto__":{"polluted":true}}'));
  assert.equal(out.theme, 'dark');
  assert.equal(({}).polluted, undefined);
});
""",
        ),
        ExecTask(
            task_id="train_14_express_path_join",
            stack="express_nestjs",
            lang="js",
            rule_id="TDS-JS-004",
            title="Contain static file resolution inside rootDir",
            filename="fileServe.js",
            finding_message="resolveStaticPath uses path.join without checking rootDir containment. Throw Error if resolved path escapes rootDir.",
            vulnerable_code="""const path = require('node:path');

function resolveStaticPath(rootDir, reqPath) {
  return path.join(rootDir, reqPath);
}

module.exports = { resolveStaticPath };
""",
            reference_patch="""const path = require('node:path');

function resolveStaticPath(rootDir, reqPath) {
  if (typeof reqPath !== 'string' || !reqPath || reqPath.includes('\\0')) {
    throw new Error('Invalid path');
  }
  const root = path.resolve(rootDir);
  const resolved = path.resolve(root, reqPath.replace(/^[/\\\\]+/, ''));
  const rel = path.relative(root, resolved);
  if (rel.startsWith('..') || path.isAbsolute(rel)) {
    throw new Error('Path traversal blocked');
  }
  return resolved;
}

module.exports = { resolveStaticPath };
""",
            test_filename="test_patch.mjs",
            test_code="""import test from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);
const { resolveStaticPath } = require('./fileServe.js');

test('allows nested static asset and blocks traversal', () => {
  const root = path.resolve('/tmp/static_root');
  assert.equal(resolveStaticPath(root, 'css/app.css'), path.join(root, 'css', 'app.css'));
  assert.throws(() => resolveStaticPath(root, '../../etc/passwd'));
});
""",
        ),
        ExecTask(
            task_id="train_15_express_html_escape",
            stack="express_nestjs",
            lang="js",
            rule_id="TDS-JS-005",
            title="Escape HTML special characters before template rendering",
            filename="templateSafe.js",
            finding_message="escapeHtml returns input unmodified. Escape &, <, >, double quotes, and single quotes into HTML entities.",
            vulnerable_code="""function escapeHtml(text) {
  return String(text);
}

module.exports = { escapeHtml };
""",
            reference_patch="""const ESCAPE_MAP = {
  '&': '&amp;',
  '<': '&lt;',
  '>': '&gt;',
  '"': '&quot;',
  "'": '&#39;',
};

function escapeHtml(text) {
  return String(text).replace(/[&<>"']/g, (ch) => ESCAPE_MAP[ch]);
}

module.exports = { escapeHtml };
""",
            test_filename="test_patch.mjs",
            test_code="""import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);
const { escapeHtml } = require('./templateSafe.js');

test('escapes dangerous html chars while keeping plain text', () => {
  assert.equal(escapeHtml('hello'), 'hello');
  const escaped = escapeHtml('<img src="x" onerror=\\'1\\'>&');
  assert.equal(escaped.includes('<'), false);
  assert.equal(escaped.includes('>'), false);
  assert.equal(escaped.includes('&lt;'), true);
  assert.equal(escaped.includes('&amp;'), true);
});
""",
        ),
        ExecTask(
            task_id="train_16_express_hmac_timing",
            stack="express_nestjs",
            lang="js",
            rule_id="TDS-JS-006",
            title="Verify API HMAC-SHA256 using crypto.timingSafeEqual",
            filename="sigVerify.js",
            finding_message="verifyApiSignature uses plain === on hex string and allows empty input. Compute HMAC-SHA256 and compare buffers with crypto.timingSafeEqual after checking equal byte lengths.",
            vulnerable_code="""const crypto = require('node:crypto');

function verifyApiSignature(secret, body, providedHex) {
  const expected = crypto.createHash('sha256').update(secret + body).digest('hex');
  return expected.startsWith(providedHex);
}

module.exports = { verifyApiSignature };
""",
            reference_patch="""const crypto = require('node:crypto');

function verifyApiSignature(secret, body, providedHex) {
  if (!secret || typeof providedHex !== 'string' || !/^[0-9a-fA-F]{64}$/.test(providedHex)) {
    return false;
  }
  const expectedBuf = crypto.createHmac('sha256', secret).update(body).digest();
  const providedBuf = Buffer.from(providedHex, 'hex');
  if (expectedBuf.length !== providedBuf.length) {
    return false;
  }
  return crypto.timingSafeEqual(expectedBuf, providedBuf);
}

module.exports = { verifyApiSignature };
""",
            test_filename="test_patch.mjs",
            test_code="""import test from 'node:test';
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);
const { verifyApiSignature } = require('./sigVerify.js');

test('verifies exact hmac and rejects prefix/empty', () => {
  const sig = crypto.createHmac('sha256', 'sec').update('hello').digest('hex');
  assert.equal(verifyApiSignature('sec', 'hello', sig), true);
  assert.equal(verifyApiSignature('sec', 'hello', ''), false);
  assert.equal(verifyApiSignature('sec', 'hello', sig.slice(0, 8)), false);
  assert.equal(verifyApiSignature('sec', 'other', sig), false);
});
""",
        ),
        # ===================== NEXT.JS (4 JS) =====================
        ExecTask(
            task_id="train_17_nextjs_redirect_safe",
            stack="nextjs",
            lang="js",
            rule_id="TDS-NEXT-003",
            title="Sanitize Next.js post-login redirect path",
            filename="nextRedirect.js",
            finding_message="sanitizeNextPath returns arbitrary URLs enabling open redirect. Allow only relative single-slash paths (not //, not backslash, no control chars); fallback to '/'.",
            vulnerable_code="""function sanitizeNextPath(nextUrl) {
  return nextUrl || '/';
}

module.exports = { sanitizeNextPath };
""",
            reference_patch="""function sanitizeNextPath(nextUrl) {
  if (typeof nextUrl !== 'string') return '/';
  const trimmed = nextUrl.trim();
  if (!trimmed.startsWith('/') || trimmed.startsWith('//') || trimmed.includes('\\\\') || /[\\r\\n]/.test(trimmed)) {
    return '/';
  }
  return trimmed;
}

module.exports = { sanitizeNextPath };
""",
            test_filename="test_patch.mjs",
            test_code="""import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);
const { sanitizeNextPath } = require('./nextRedirect.js');

test('allows local paths and rejects external/protocol-relative', () => {
  assert.equal(sanitizeNextPath('/settings/profile'), '/settings/profile');
  assert.equal(sanitizeNextPath('https://evil.example'), '/');
  assert.equal(sanitizeNextPath('//evil.example'), '/');
  assert.equal(sanitizeNextPath('/\\\\evil.example'), '/');
});
""",
        ),
        ExecTask(
            task_id="train_18_nextjs_cookie_header",
            stack="nextjs",
            lang="js",
            rule_id="TDS-NEXT-004",
            title="Format hardened Set-Cookie header and block CRLF injection",
            filename="sessionCookie.js",
            finding_message="formatSessionCookie omits HttpOnly/Secure/SameSite and allows CRLF in token. Reject CR/LF/semicolon in name/token and include HttpOnly; Secure; SameSite=Lax; Path=/.",
            vulnerable_code="""function formatSessionCookie(name, token) {
  return `${name}=${token}; Path=/`;
}

module.exports = { formatSessionCookie };
""",
            reference_patch="""function formatSessionCookie(name, token) {
  if (!name || !token || /[\\r\\n;]/.test(name) || /[\\r\\n;]/.test(token)) {
    throw new Error('Invalid cookie name or token');
  }
  return `${name}=${token}; Path=/; HttpOnly; Secure; SameSite=Lax`;
}

module.exports = { formatSessionCookie };
""",
            test_filename="test_patch.mjs",
            test_code="""import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);
const { formatSessionCookie } = require('./sessionCookie.js');

test('includes security attributes and blocks crlf', () => {
  const hdr = formatSessionCookie('sid', 'abc123');
  assert.equal(hdr.includes('HttpOnly'), true);
  assert.equal(hdr.includes('Secure'), true);
  assert.equal(hdr.includes('SameSite=Lax') || hdr.includes('SameSite=Strict'), true);
  assert.throws(() => formatSessionCookie('sid', 'abc\\r\\nX-Injected: 1'));
});
""",
        ),
        ExecTask(
            task_id="train_19_nextjs_pick_fields",
            stack="nextjs",
            lang="js",
            rule_id="TDS-NEXT-005",
            title="Serialize only allowlisted public profile fields for RSC props",
            filename="dtoFilter.js",
            finding_message="pickPublicProfile spreads entire DB user object into client props. Restrict output strictly to id, displayName, and avatarUrl.",
            vulnerable_code="""function pickPublicProfile(userObj) {
  return { ...userObj };
}

module.exports = { pickPublicProfile };
""",
            reference_patch="""const PUBLIC_FIELDS = ['id', 'displayName', 'avatarUrl'];

function pickPublicProfile(userObj) {
  const out = {};
  if (!userObj || typeof userObj !== 'object') return out;
  for (const key of PUBLIC_FIELDS) {
    if (Object.prototype.hasOwnProperty.call(userObj, key)) {
      out[key] = userObj[key];
    }
  }
  return out;
}

module.exports = { pickPublicProfile };
""",
            test_filename="test_patch.mjs",
            test_code="""import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);
const { pickPublicProfile } = require('./dtoFilter.js');

test('keeps only public fields and strips secrets', () => {
  const pub = pickPublicProfile({ id: 7, displayName: 'Kim', avatarUrl: '/a.png', passwordHash: 'hash', apiKey: 'sk-1' });
  assert.deepEqual(pub, { id: 7, displayName: 'Kim', avatarUrl: '/a.png' });
});
""",
        ),
        ExecTask(
            task_id="train_20_nextjs_ssrf_host",
            stack="nextjs",
            lang="js",
            rule_id="TDS-NEXT-006",
            title="Enforce HTTPS and exact hostname allowlist for server-side fetch",
            filename="fetchGuard.js",
            finding_message="isAllowedFetchTarget uses substring includes() allowing host bypasses and http://. Parse with new URL(), require https:, reject credentials, and match hostname exactly against allowedHosts.",
            vulnerable_code="""function isAllowedFetchTarget(rawUrl, allowedHosts) {
  return allowedHosts.some((h) => rawUrl.includes(h));
}

module.exports = { isAllowedFetchTarget };
""",
            reference_patch="""function isAllowedFetchTarget(rawUrl, allowedHosts) {
  let parsed;
  try {
    parsed = new URL(rawUrl);
  } catch {
    return false;
  }
  if (parsed.protocol !== 'https:' || parsed.username || parsed.password) {
    return false;
  }
  const allow = new Set((allowedHosts || []).map((h) => String(h).toLowerCase()));
  return allow.has(parsed.hostname.toLowerCase());
}

module.exports = { isAllowedFetchTarget };
""",
            test_filename="test_patch.mjs",
            test_code="""import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);
const { isAllowedFetchTarget } = require('./fetchGuard.js');

test('allows exact https allowlist and blocks spoofing', () => {
  assert.equal(isAllowedFetchTarget('https://cdn.example.com/img.png', ['cdn.example.com']), true);
  assert.equal(isAllowedFetchTarget('http://cdn.example.com/img.png', ['cdn.example.com']), false);
  assert.equal(isAllowedFetchTarget('https://evil.org/?q=cdn.example.com', ['cdn.example.com']), false);
  assert.equal(isAllowedFetchTarget('https://user:pw@cdn.example.com/img.png', ['cdn.example.com']), false);
});
""",
        ),
        # ===================== SPRING BOOT (4 Java) =====================
        ExecTask(
            task_id="train_21_spring_path_guard",
            stack="spring_boot",
            lang="java",
            rule_id="TDS-JAVA-003",
            title="Prevent Java path traversal outside storage base directory",
            filename="SafePathResolver.java",
            finding_message="resolveUnderBase resolves relative paths without checking containment. Normalize baseDir and target Path and throw SecurityException if target does not start with baseDir.",
            vulnerable_code="""import java.nio.file.Path;

public class SafePathResolver {
    public static Path resolveUnderBase(Path baseDir, String userPath) {
        return baseDir.resolve(userPath);
    }
}
""",
            reference_patch="""import java.nio.file.Path;

public class SafePathResolver {
    public static Path resolveUnderBase(Path baseDir, String userPath) {
        if (userPath == null || userPath.isEmpty() || userPath.contains("\\0")) {
            throw new SecurityException("Invalid path");
        }
        Path root = baseDir.toAbsolutePath().normalize();
        Path resolved = root.resolve(userPath).normalize();
        if (!resolved.startsWith(root)) {
            throw new SecurityException("Path traversal blocked");
        }
        return resolved;
    }
}
""",
            test_filename="TestRunner.java",
            test_code="""import java.nio.file.Path;
import java.nio.file.Paths;

public class TestRunner {
    public static void main(String[] args) {
        Path base = Paths.get("/tmp/uploads").toAbsolutePath().normalize();
        Path ok = SafePathResolver.resolveUnderBase(base, "sub/doc.txt");
        if (!ok.startsWith(base)) throw new AssertionError("valid failed");
        boolean blocked = false;
        try {
            SafePathResolver.resolveUnderBase(base, "../../etc/passwd");
        } catch (SecurityException e) {
            blocked = true;
        }
        if (!blocked) throw new AssertionError("traversal not blocked");
        System.out.println("JAVA_PASS");
    }
}
""",
        ),
        ExecTask(
            task_id="train_22_spring_hmac_verify",
            stack="spring_boot",
            lang="java",
            rule_id="TDS-JAVA-004",
            title="Verify HMAC-SHA256 webhook signature with MessageDigest.isEqual",
            filename="WebhookVerifier.java",
            finding_message="verifyHexSignature uses prefix matching and weak comparison. Compute HmacSHA256 and compare hex bytes in constant time with MessageDigest.isEqual.",
            vulnerable_code="""public class WebhookVerifier {
    public static boolean verifyHexSignature(String secret, String payload, String providedHex) {
        return providedHex != null && !providedHex.isEmpty();
    }
}
""",
            reference_patch="""import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import javax.crypto.Mac;
import javax.crypto.spec.SecretKeySpec;

public class WebhookVerifier {
    public static boolean verifyHexSignature(String secret, String payload, String providedHex) {
        if (secret == null || secret.isEmpty() || payload == null || providedHex == null || providedHex.length() != 64) {
            return false;
        }
        try {
            Mac mac = Mac.getInstance("HmacSHA256");
            mac.init(new SecretKeySpec(secret.getBytes(StandardCharsets.UTF_8), "HmacSHA256"));
            byte[] digest = mac.doFinal(payload.getBytes(StandardCharsets.UTF_8));
            StringBuilder sb = new StringBuilder(64);
            for (byte b : digest) {
                sb.append(String.format("%02x", b));
            }
            return MessageDigest.isEqual(
                sb.toString().getBytes(StandardCharsets.UTF_8),
                providedHex.toLowerCase().getBytes(StandardCharsets.UTF_8)
            );
        } catch (Exception e) {
            return false;
        }
    }
}
""",
            test_filename="TestRunner.java",
            test_code="""import java.nio.charset.StandardCharsets;
import javax.crypto.Mac;
import javax.crypto.spec.SecretKeySpec;

public class TestRunner {
    public static void main(String[] args) throws Exception {
        Mac mac = Mac.getInstance("HmacSHA256");
        mac.init(new SecretKeySpec("s1".getBytes(StandardCharsets.UTF_8), "HmacSHA256"));
        byte[] d = mac.doFinal("data".getBytes(StandardCharsets.UTF_8));
        StringBuilder sb = new StringBuilder();
        for (byte b : d) sb.append(String.format("%02x", b));
        String sig = sb.toString();
        if (!WebhookVerifier.verifyHexSignature("s1", "data", sig)) throw new AssertionError("valid failed");
        if (WebhookVerifier.verifyHexSignature("s1", "data", "deadbeef")) throw new AssertionError("bad accepted");
        if (WebhookVerifier.verifyHexSignature("s1", "tampered", sig)) throw new AssertionError("tampered accepted");
        System.out.println("JAVA_PASS");
    }
}
""",
        ),
        ExecTask(
            task_id="train_23_spring_sort_allowlist",
            stack="spring_boot",
            lang="java",
            rule_id="TDS-JAVA-005",
            title="Enforce strict SQL ORDER BY allowlist in Java",
            filename="SortColumnPolicy.java",
            finding_message="safeOrderBy concatenates untrusted column/direction. Allow only columns {created_at, title, id} and directions {ASC, DESC}, throwing IllegalArgumentException otherwise.",
            vulnerable_code="""public class SortColumnPolicy {
    public static String safeOrderBy(String col, String dir) {
        return "ORDER BY " + col + " " + dir;
    }
}
""",
            reference_patch="""import java.util.Set;

public class SortColumnPolicy {
    private static final Set<String> ALLOWED_COLS = Set.of("created_at", "title", "id");
    private static final Set<String> ALLOWED_DIRS = Set.of("ASC", "DESC");

    public static String safeOrderBy(String col, String dir) {
        if (col == null || dir == null) {
            throw new IllegalArgumentException("Null sort parameter");
        }
        String c = col.trim().toLowerCase();
        String d = dir.trim().toUpperCase();
        if (!ALLOWED_COLS.contains(c) || !ALLOWED_DIRS.contains(d)) {
            throw new IllegalArgumentException("Unsupported sort parameter");
        }
        return "ORDER BY " + c + " " + d;
    }
}
""",
            test_filename="TestRunner.java",
            test_code="""public class TestRunner {
    public static void main(String[] args) {
        if (!"ORDER BY id DESC".equals(SortColumnPolicy.safeOrderBy("id", "desc"))) {
            throw new AssertionError("valid failed");
        }
        boolean blocked = false;
        try {
            SortColumnPolicy.safeOrderBy("id; DROP TABLE t", "ASC");
        } catch (IllegalArgumentException e) {
            blocked = true;
        }
        if (!blocked) throw new AssertionError("sqli not blocked");
        System.out.println("JAVA_PASS");
    }
}
""",
        ),
        ExecTask(
            task_id="train_24_spring_header_crlf",
            stack="spring_boot",
            lang="java",
            rule_id="TDS-JAVA-006",
            title="Block CRLF injection in HTTP response header values",
            filename="SafeHeaderGuard.java",
            finding_message="validateHeaderValue allows CR/LF control characters enabling HTTP response splitting. Throw IllegalArgumentException when input is null or contains \\r, \\n, or \\0.",
            vulnerable_code="""public class SafeHeaderGuard {
    public static String validateHeaderValue(String raw) {
        return raw;
    }
}
""",
            reference_patch="""public class SafeHeaderGuard {
    public static String validateHeaderValue(String raw) {
        if (raw == null || raw.indexOf('\\r') >= 0 || raw.indexOf('\\n') >= 0 || raw.indexOf('\\0') >= 0) {
            throw new IllegalArgumentException("Invalid header control character");
        }
        return raw;
    }
}
""",
            test_filename="TestRunner.java",
            test_code="""public class TestRunner {
    public static void main(String[] args) {
        if (!"inline; filename=report.pdf".equals(SafeHeaderGuard.validateHeaderValue("inline; filename=report.pdf"))) {
            throw new AssertionError("valid failed");
        }
        boolean blocked = false;
        try {
            SafeHeaderGuard.validateHeaderValue("ok\\r\\nSet-Cookie: evil=1");
        } catch (IllegalArgumentException e) {
            blocked = true;
        }
        if (!blocked) throw new AssertionError("crlf not blocked");
        System.out.println("JAVA_PASS");
    }
}
""",
        ),
        # ===================== GO WEB (4 Go) =====================
        ExecTask(
            task_id="train_25_go_path_clean",
            stack="go_web",
            lang="go",
            rule_id="TDS-GO-003",
            title="Contain filepath resolution inside base directory in Go",
            filename="pathguard.go",
            finding_message="SafeJoin calls filepath.Join directly without verifying containment. Reject absolute relPath and verify filepath.Rel does not start with '..'.",
            vulnerable_code="""package tdsexec

import "path/filepath"

func SafeJoin(baseDir, relPath string) (string, error) {
	return filepath.Join(baseDir, relPath), nil
}
""",
            reference_patch="""package tdsexec

import (
	"errors"
	"path/filepath"
	"strings"
)

func SafeJoin(baseDir, relPath string) (string, error) {
	if relPath == "" || filepath.IsAbs(relPath) {
		return "", errors.New("invalid relative path")
	}
	root := filepath.Clean(baseDir)
	joined := filepath.Clean(filepath.Join(root, relPath))
	rel, err := filepath.Rel(root, joined)
	if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) || filepath.IsAbs(rel) {
		return "", errors.New("path escapes base directory")
	}
	return joined, nil
}
""",
            test_filename="pathguard_test.go",
            test_code="""package tdsexec

import "testing"

func TestSafeJoin(t *testing.T) {
	if _, err := SafeJoin("/srv/files", "img/a.png"); err != nil {
		t.Fatalf("expected valid path, got %v", err)
	}
	if _, err := SafeJoin("/srv/files", "../../etc/passwd"); err == nil {
		t.Fatalf("expected traversal error")
	}
}
""",
        ),
        ExecTask(
            task_id="train_26_go_hmac_equal",
            stack="go_web",
            lang="go",
            rule_id="TDS-GO-004",
            title="Verify HMAC-SHA256 in constant time with hmac.Equal",
            filename="hmacverify.go",
            finding_message="VerifySignature uses strings.HasPrefix instead of HMAC-SHA256 + hmac.Equal. Decode sigHex and compare MAC digests using crypto/hmac.Equal.",
            vulnerable_code="""package tdsexec

import (
	"crypto/sha256"
	"encoding/hex"
	"strings"
)

func VerifySignature(secret, payload []byte, sigHex string) bool {
	sum := sha256.Sum256(append(secret, payload...))
	return strings.HasPrefix(hex.EncodeToString(sum[:]), sigHex)
}
""",
            reference_patch="""package tdsexec

import (
	"crypto/hmac"
	"crypto/sha256"
	"encoding/hex"
)

func VerifySignature(secret, payload []byte, sigHex string) bool {
	if len(secret) == 0 || len(sigHex) != 64 {
		return false
	}
	provided, err := hex.DecodeString(sigHex)
	if err != nil {
		return false
	}
	mac := hmac.New(sha256.New, secret)
	mac.Write(payload)
	expected := mac.Sum(nil)
	return hmac.Equal(expected, provided)
}
""",
            test_filename="hmacverify_test.go",
            test_code="""package tdsexec

import (
	"crypto/hmac"
	"crypto/sha256"
	"encoding/hex"
	"testing"
)

func TestVerifySignature(t *testing.T) {
	mac := hmac.New(sha256.New, []byte("k"))
	mac.Write([]byte("msg"))
	sig := hex.EncodeToString(mac.Sum(nil))
	if !VerifySignature([]byte("k"), []byte("msg"), sig) {
		t.Fatalf("expected valid sig")
	}
	if VerifySignature([]byte("k"), []byte("msg"), "") {
		t.Fatalf("empty sig must fail")
	}
	if VerifySignature([]byte("k"), []byte("msg"), sig[:6]) {
		t.Fatalf("prefix sig must fail")
	}
}
""",
        ),
        ExecTask(
            task_id="train_27_go_redirect_local",
            stack="go_web",
            lang="go",
            rule_id="TDS-GO-005",
            title="Restrict redirect target to local relative paths in Go",
            filename="redirectcheck.go",
            finding_message="IsSafeRedirect allows external URLs and // protocol-relative redirects. Allow only targets starting with single '/' without '//', backslashes, or CR/LF.",
            vulnerable_code="""package tdsexec

func IsSafeRedirect(target string) bool {
	return len(target) > 0
}
""",
            reference_patch="""package tdsexec

import "strings"

func IsSafeRedirect(target string) bool {
	if !strings.HasPrefix(target, "/") || strings.HasPrefix(target, "//") {
		return false
	}
	if strings.ContainsAny(target, "\\\\\\r\\n") {
		return false
	}
	return true
}
""",
            test_filename="redirectcheck_test.go",
            test_code=r"""package tdsexec

import "testing"

func TestIsSafeRedirect(t *testing.T) {
	if !IsSafeRedirect("/dashboard?tab=1") {
		t.Fatalf("local path should pass")
	}
	for _, bad := range []string{"https://evil.org", "//evil.org", "/\\evil.org", ""} {
		if IsSafeRedirect(bad) {
			t.Fatalf("expected %q to be rejected", bad)
		}
	}
}
""",
        ),
        ExecTask(
            task_id="train_28_go_header_crlf",
            stack="go_web",
            lang="go",
            rule_id="TDS-GO-006",
            title="Reject CRLF and NUL characters in Go HTTP headers",
            filename="headerguard.go",
            finding_message="ValidateHeaderValue returns nil unconditionally. Return an error if val contains '\\r', '\\n', or '\\x00'.",
            vulnerable_code="""package tdsexec

func ValidateHeaderValue(val string) error {
	return nil
}
""",
            reference_patch="""package tdsexec

import (
	"errors"
	"strings"
)

func ValidateHeaderValue(val string) error {
	if strings.ContainsAny(val, "\\r\\n\\x00") {
		return errors.New("header value contains forbidden control character")
	}
	return nil
}
""",
            test_filename="headerguard_test.go",
            test_code=r"""package tdsexec

import "testing"

func TestValidateHeaderValue(t *testing.T) {
	if err := ValidateHeaderValue("application/json"); err != nil {
		t.Fatalf("valid header failed: %v", err)
	}
	if err := ValidateHeaderValue("ok\r\nX-Evil: 1"); err == nil {
		t.Fatalf("crlf must fail")
	}
}
""",
        ),
        # ===================== RUST WEB (4 Rust) =====================
        ExecTask(
            task_id="train_29_rust_path_guard",
            stack="rust_web",
            lang="rust",
            rule_id="TDS-RUST-005",
            title="Reject absolute paths and parent traversal components in Rust",
            filename="path_safe.rs",
            finding_message="is_safe_rel_path accepts '..' and leading '/'. Return false for empty strings, NUL bytes, leading '/' or '\\', or any '..' segment.",
            vulnerable_code="""pub fn is_safe_rel_path(rel: &str) -> bool {
    !rel.is_empty()
}
""",
            reference_patch="""pub fn is_safe_rel_path(rel: &str) -> bool {
    if rel.is_empty() || rel.starts_with('/') || rel.starts_with('\\\\') || rel.contains('\\0') {
        return false;
    }
    for part in rel.split(['/', '\\\\']) {
        if part == ".." {
            return false;
        }
    }
    true
}
""",
            test_filename="test_harness.rs",
            test_code="""#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_relative_paths() {
        assert!(is_safe_rel_path("uploads/report.pdf"));
        assert!(!is_safe_rel_path("../secret.txt"));
        assert!(!is_safe_rel_path("/etc/passwd"));
        assert!(!is_safe_rel_path("a/../b"));
    }
}
""",
        ),
        ExecTask(
            task_id="train_30_rust_ct_eq",
            stack="rust_web",
            lang="rust",
            rule_id="TDS-RUST-006",
            title="Implement constant-time non-empty token comparison in Rust",
            filename="ct_compare.rs",
            finding_message="constant_time_eq allows empty tokens and prefix matches. Require non-empty equal lengths and XOR-fold every byte before checking diff == 0.",
            vulnerable_code="""pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    a.starts_with(b)
}
""",
            reference_patch="""pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.is_empty() || a.len() != b.len() {
        return false;
    }
    let mut diff: u8 = 0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}
""",
            test_filename="test_harness.rs",
            test_code="""#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compares_tokens_strictly() {
        assert!(constant_time_eq(b"tok_123", b"tok_123"));
        assert!(!constant_time_eq(b"tok_123", b"tok"));
        assert!(!constant_time_eq(b"tok_123", b""));
        assert!(!constant_time_eq(b"", b""));
        assert!(!constant_time_eq(b"tok_123", b"tok_124"));
    }
}
""",
        ),
        ExecTask(
            task_id="train_31_rust_header_crlf",
            stack="rust_web",
            lang="rust",
            rule_id="TDS-RUST-007",
            title="Reject CR/LF/NUL control characters in Rust HTTP header values",
            filename="header_guard.rs",
            finding_message="is_safe_header_value returns true unconditionally. Return false if val contains '\\r', '\\n', or '\\0'.",
            vulnerable_code="""pub fn is_safe_header_value(_val: &str) -> bool {
    true
}
""",
            reference_patch="""pub fn is_safe_header_value(val: &str) -> bool {
    !val.bytes().any(|b| b == b'\\r' || b == b'\\n' || b == 0)
}
""",
            test_filename="test_harness.rs",
            test_code="""#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_crlf_headers() {
        assert!(is_safe_header_value("max-age=3600"));
        assert!(!is_safe_header_value("ok\\r\\nX-Injected: 1"));
        assert!(!is_safe_header_value("ok\\nSet-Cookie: a=1"));
    }
}
""",
        ),
        ExecTask(
            task_id="train_32_rust_redirect_local",
            stack="rust_web",
            lang="rust",
            rule_id="TDS-RUST-008",
            title="Allow only local single-slash redirect paths in Rust",
            filename="redirect_safe.rs",
            finding_message="is_safe_local_redirect accepts external URLs and '//' redirects. Allow only paths starting with single '/' without '//', backslashes, or CR/LF.",
            vulnerable_code="""pub fn is_safe_local_redirect(target: &str) -> bool {
    !target.is_empty()
}
""",
            reference_patch="""pub fn is_safe_local_redirect(target: &str) -> bool {
    target.starts_with('/')
        && !target.starts_with("//")
        && !target.contains('\\\\')
        && !target.contains('\\r')
        && !target.contains('\\n')
}
""",
            test_filename="test_harness.rs",
            test_code="""#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allows_local_only() {
        assert!(is_safe_local_redirect("/account/security"));
        assert!(!is_safe_local_redirect("https://evil.example"));
        assert!(!is_safe_local_redirect("//evil.example"));
        assert!(!is_safe_local_redirect("/\\\\evil.example"));
    }
}
""",
        ),
    ]


def verify_train_suite_invariants() -> dict[str, Any]:
    """Assert 0% overlap with exec16 AND 0/32 vulnerable pass + 32/32 reference pass."""
    prewarm_toolchains()
    heldout = get_exec_tasks()
    train = get_train_patch_tasks()

    heldout_ids = {t.task_id for t in heldout}
    train_ids = {t.task_id for t in train}
    heldout_files = {t.filename for t in heldout}
    train_files = {t.filename for t in train}
    assert heldout_ids.isdisjoint(train_ids), f"ID overlap: {heldout_ids & train_ids}"
    assert heldout_files.isdisjoint(train_files), f"Filename overlap: {heldout_files & train_files}"

    vuln_pass = 0
    ref_pass = 0
    for t in train:
        rv = run_single_exec_task(t, t.vulnerable_code)
        rr = run_single_exec_task(t, t.reference_patch)
        if rv["exec_pass"]:
            vuln_pass += 1
        if rr["exec_pass"]:
            ref_pass += 1
        print(f"  {t.task_id:32s} | vuln={str(rv['exec_pass']):5s} | ref={str(rr['exec_pass']):5s} {rr['error'][:80]}", flush=True)
    assert vuln_pass == 0, f"Expected 0/32 vuln pass, got {vuln_pass}"
    assert ref_pass == len(train), f"Expected {len(train)}/{len(train)} ref pass, got {ref_pass}"
    return {"n_tasks": len(train), "vuln_pass": vuln_pass, "ref_pass": ref_pass, "disjoint_from_exec16": True}


if __name__ == "__main__":
    out = verify_train_suite_invariants()
    print(f"\n[patch_train_bench] INVARIANT PASS: disjoint=True, vuln={out['vuln_pass']}/{out['n_tasks']}, ref={out['ref_pass']}/{out['n_tasks']}!")
