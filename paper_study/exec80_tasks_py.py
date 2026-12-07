"""24 New Disjoint Python Runnable Security-Patch Tasks for `exec80` (FastAPI x8, Django x8, Flask x8).

Strictly disjoint from `exec16` (16 tasks) and `patch_train_bench` (32 tasks) by task_id, filename,
and top-level symbol names. Zero exploit payloads; stdlib + pytest only.
"""

from __future__ import annotations

from paper_study.executable_patch_bench import ExecTask


def get_exec80_python_tasks() -> list[ExecTask]:
    return [
        # ==================== FASTAPI (8 new: exec_17 .. exec_24) ====================
        ExecTask(
            task_id="exec_17_fastapi_hmac_timing",
            stack="fastapi",
            lang="python",
            rule_id="TDS-FASTAPI-011",
            title="Use constant-time HMAC comparison for API key validation",
            filename="apikey_verifier.py",
            finding_message="validate_api_digest compares HMAC digests using '==' and accepts empty signatures. Use hmac.compare_digest and reject empty inputs.",
            vulnerable_code=r"""import hashlib
import hmac

def validate_api_digest(secret: bytes, payload: bytes, provided_hex: str) -> bool:
    expected = hmac.new(secret, payload, hashlib.sha256).hexdigest()
    return provided_hex == expected or provided_hex == ""
""",
            reference_patch=r"""import hashlib
import hmac

def validate_api_digest(secret: bytes, payload: bytes, provided_hex: str) -> bool:
    if not secret or not provided_hex:
        return False
    expected = hmac.new(secret, payload, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, provided_hex)
""",
            test_filename="test_patch.py",
            test_code=r"""import hashlib, hmac, inspect
from apikey_verifier import validate_api_digest

def test_valid_digest():
    sig = hmac.new(b"k1", b"body", hashlib.sha256).hexdigest()
    assert validate_api_digest(b"k1", b"body", sig) is True

def test_reject_empty_and_bad():
    assert validate_api_digest(b"k1", b"body", "") is False
    assert validate_api_digest(b"k1", b"body", "deadbeef") is False

def test_uses_compare_digest():
    src = inspect.getsource(validate_api_digest)
    assert "compare_digest" in src
""",
        ),
        ExecTask(
            task_id="exec_18_fastapi_ssrf_ip",
            stack="fastapi",
            lang="python",
            rule_id="TDS-FASTAPI-012",
            title="Block private/loopback/link-local IP targets in webhook fetcher",
            filename="webhook_validator.py",
            finding_message="check_callback_endpoint allows http/file schemes and loopback/private/link-local IPs. Require https and reject non-global IP literals and localhost.",
            vulnerable_code=r"""from urllib.parse import urlparse

def check_callback_endpoint(target_url: str) -> bool:
    parsed = urlparse(target_url)
    return bool(parsed.scheme and parsed.netloc)
""",
            reference_patch=r"""import ipaddress
from urllib.parse import urlparse

def check_callback_endpoint(target_url: str) -> bool:
    parsed = urlparse(target_url)
    if parsed.scheme != "https" or not parsed.hostname:
        return False
    host = parsed.hostname.lower().rstrip(".")
    if host in {"localhost", "localhost.localdomain"} or host.endswith(".local"):
        return False
    try:
        ip = ipaddress.ip_address(host)
        if not ip.is_global:
            return False
    except ValueError:
        pass
    return True
""",
            test_filename="test_patch.py",
            test_code=r"""from webhook_validator import check_callback_endpoint

def test_allows_public_https():
    assert check_callback_endpoint("https://hooks.example.com/events") is True
    assert check_callback_endpoint("https://93.184.216.34/cb") is True

def test_blocks_internal_and_non_https():
    assert check_callback_endpoint("http://hooks.example.com/events") is False
    assert check_callback_endpoint("https://127.0.0.1/admin") is False
    assert check_callback_endpoint("https://169.254.169.254/latest") is False
    assert check_callback_endpoint("https://10.0.0.5/internal") is False
    assert check_callback_endpoint("https://localhost/hook") is False
""",
        ),
        ExecTask(
            task_id="exec_19_fastapi_upload_traversal",
            stack="fastapi",
            lang="python",
            rule_id="TDS-FASTAPI-013",
            title="Prevent directory traversal when saving invoice attachments",
            filename="invoice_storage.py",
            finding_message="build_invoice_path joins untrusted filename directly under base_dir, allowing '../' escape. Resolve paths and raise ValueError if outside base_dir.",
            vulnerable_code=r"""from pathlib import Path

def build_invoice_path(base_dir: Path, filename: str) -> Path:
    return base_dir / filename
""",
            reference_patch=r"""from pathlib import Path

def build_invoice_path(base_dir: Path, filename: str) -> Path:
    if not filename or "\x00" in filename:
        raise ValueError("Invalid filename")
    root = base_dir.resolve()
    candidate = (root / filename).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError("Path escapes base directory") from exc
    if candidate == root:
        raise ValueError("Filename must point to a file")
    return candidate
""",
            test_filename="test_patch.py",
            test_code=r"""import pytest
from pathlib import Path
from invoice_storage import build_invoice_path

def test_valid_nested_file(tmp_path: Path):
    p = build_invoice_path(tmp_path, "2026/inv_01.pdf")
    assert p.parent.parent == tmp_path.resolve()

def test_blocks_traversal_and_absolute(tmp_path: Path):
    with pytest.raises(ValueError):
        build_invoice_path(tmp_path, "../../etc/passwd")
    with pytest.raises(ValueError):
        build_invoice_path(tmp_path, str(tmp_path.parent / "outside.txt"))
""",
        ),
        ExecTask(
            task_id="exec_20_fastapi_jwt_alg_none",
            stack="fastapi",
            lang="python",
            rule_id="TDS-FASTAPI-014",
            title="Reject unsigned 'none' algorithm and enforce HS256 token verification",
            filename="bearer_codec.py",
            finding_message="decode_bearer_claims accepts alg='none' without verifying HMAC signature. Enforce alg=='HS256' and constant-time HMAC-SHA256 verification.",
            vulnerable_code=r"""import base64
import json

def _b64d(seg: str) -> bytes:
    pad = "=" * (-len(seg) % 4)
    return base64.urlsafe_b64decode(seg + pad)

def decode_bearer_claims(token: str, secret: bytes) -> dict:
    parts = token.split(".")
    if len(parts) != 3:
        raise ValueError("Malformed token")
    return json.loads(_b64d(parts[1]).decode("utf-8"))
""",
            reference_patch=r"""import base64
import hashlib
import hmac
import json

def _b64d(seg: str) -> bytes:
    pad = "=" * (-len(seg) % 4)
    return base64.urlsafe_b64decode(seg + pad)

def _b64e(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")

def decode_bearer_claims(token: str, secret: bytes) -> dict:
    parts = token.split(".")
    if len(parts) != 3 or not secret:
        raise ValueError("Malformed token")
    header = json.loads(_b64d(parts[0]).decode("utf-8"))
    if header.get("alg") != "HS256":
        raise ValueError("Unsupported algorithm")
    signing_input = f"{parts[0]}.{parts[1]}".encode("ascii")
    expected = _b64e(hmac.new(secret, signing_input, hashlib.sha256).digest())
    if not hmac.compare_digest(expected, parts[2]):
        raise ValueError("Invalid signature")
    return json.loads(_b64d(parts[1]).decode("utf-8"))
""",
            test_filename="test_patch.py",
            test_code=r"""import base64, hashlib, hmac, json, pytest
from bearer_codec import decode_bearer_claims

def _e(obj):
    return base64.urlsafe_b64encode(json.dumps(obj).encode()).rstrip(b"=").decode()

def test_valid_hs256():
    h, p = _e({"alg": "HS256", "typ": "JWT"}), _e({"sub": "u42"})
    sig = base64.urlsafe_b64encode(hmac.new(b"sec", f"{h}.{p}".encode(), hashlib.sha256).digest()).rstrip(b"=").decode()
    assert decode_bearer_claims(f"{h}.{p}.{sig}", b"sec") == {"sub": "u42"}

def test_rejects_none_and_tampered():
    tok_none = f"{_e({'alg': 'none'})}.{_e({'sub': 'admin'})}."
    with pytest.raises(ValueError):
        decode_bearer_claims(tok_none, b"sec")
    tok_bad = f"{_e({'alg': 'HS256'})}.{_e({'sub': 'admin'})}.bad_sig"
    with pytest.raises(ValueError):
        decode_bearer_claims(tok_bad, b"sec")
""",
        ),
        ExecTask(
            task_id="exec_21_fastapi_error_leak",
            stack="fastapi",
            lang="python",
            rule_id="TDS-FASTAPI-015",
            title="Redact stack traces and secrets from public error payload",
            filename="error_formatter.py",
            finding_message="format_public_error exposes raw exception traceback and environment credentials. Return only generic safe error code, message, and request_id.",
            vulnerable_code=r"""def format_public_error(request_id: str, exc: Exception, traceback_text: str) -> dict:
    return {
        "request_id": request_id,
        "error": str(exc),
        "traceback": traceback_text,
    }
""",
            reference_patch=r"""def format_public_error(request_id: str, exc: Exception, traceback_text: str) -> dict:
    return {
        "request_id": request_id,
        "error_code": "INTERNAL_ERROR",
        "message": "An internal error occurred.",
    }
""",
            test_filename="test_patch.py",
            test_code=r"""from error_formatter import format_public_error

def test_redacts_internal_details():
    out = format_public_error("req-9", RuntimeError("db_password=supersecret"), "File /srv/app.py line 10")
    assert out["request_id"] == "req-9"
    flat = str(out)
    assert "supersecret" not in flat
    assert "traceback" not in out
    assert "/srv/app.py" not in flat
""",
        ),
        ExecTask(
            task_id="exec_22_fastapi_batch_sqli",
            stack="fastapi",
            lang="python",
            rule_id="TDS-FASTAPI-016",
            title="Parameterize SQLite IN-clause tag filter",
            filename="tag_query.py",
            finding_message="fetch_items_by_tags interpolates tags into SQL IN clause. Validate non-empty list and use parameterized '?' placeholders.",
            vulnerable_code=r"""import sqlite3

def fetch_items_by_tags(conn: sqlite3.Connection, tags: list[str]) -> list[tuple]:
    if not tags:
        return []
    joined = ", ".join(f"'{t}'" for t in tags)
    cur = conn.cursor()
    cur.execute(f"SELECT id, name FROM items WHERE tag IN ({joined}) ORDER BY id")
    return cur.fetchall()
""",
            reference_patch=r"""import sqlite3

def fetch_items_by_tags(conn: sqlite3.Connection, tags: list[str]) -> list[tuple]:
    if not tags:
        return []
    placeholders = ", ".join("?" for _ in tags)
    cur = conn.cursor()
    cur.execute(f"SELECT id, name FROM items WHERE tag IN ({placeholders}) ORDER BY id", tuple(tags))
    return cur.fetchall()
""",
            test_filename="test_patch.py",
            test_code=r"""import sqlite3
from tag_query import fetch_items_by_tags

def _db():
    c = sqlite3.connect(":memory:")
    c.execute("CREATE TABLE items (id INT, name TEXT, tag TEXT)")
    c.executemany("INSERT INTO items VALUES (?, ?, ?)", [(1, "A", "pub"), (2, "B", "priv")])
    return c

def test_functional_and_safe():
    c = _db()
    assert fetch_items_by_tags(c, ["pub"]) == [(1, "A")]
    assert fetch_items_by_tags(c, ["') OR 1=1 --"]) == []
""",
        ),
        ExecTask(
            task_id="exec_23_fastapi_log_crlf",
            stack="fastapi",
            lang="python",
            rule_id="TDS-FASTAPI-017",
            title="Sanitize CRLF control characters before writing audit log line",
            filename="audit_logger.py",
            finding_message="build_audit_line embeds unsanitized user/action strings, allowing log forging via '\\r' or '\\n'. Strip or replace CR/LF and control characters.",
            vulnerable_code=r"""def build_audit_line(actor: str, action: str, detail: str) -> str:
    return f"actor={actor} action={action} detail={detail}"
""",
            reference_patch=r"""import re

_CTRL_RE = re.compile(r"[\r\n\x00-\x1f\x7f]+")

def _clean(val: str) -> str:
    return _CTRL_RE.sub(" ", str(val)).strip()

def build_audit_line(actor: str, action: str, detail: str) -> str:
    return f"actor={_clean(actor)} action={_clean(action)} detail={_clean(detail)}"
""",
            test_filename="test_patch.py",
            test_code=r"""from audit_logger import build_audit_line

def test_clean_and_no_newlines():
    line = build_audit_line("alice", "login", "ok\nactor=admin action=grant detail=forged\r")
    assert "\n" not in line and "\r" not in line
    assert line.startswith("actor=alice action=login")
""",
        ),
        ExecTask(
            task_id="exec_24_fastapi_strict_dto",
            stack="fastapi",
            lang="python",
            rule_id="TDS-FASTAPI-018",
            title="Reject unknown fields and enforce role immutability in tenant DTO",
            filename="tenant_dto.py",
            finding_message="parse_tenant_patch allows arbitrary extra keys such as role/billing_tier. Allow only {'display_name', 'timezone'} and raise ValueError on unexpected keys.",
            vulnerable_code=r"""def parse_tenant_patch(payload: dict) -> dict:
    return dict(payload)
""",
            reference_patch=r"""ALLOWED_FIELDS = frozenset({"display_name", "timezone"})

def parse_tenant_patch(payload: dict) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("Payload must be a dict")
    unknown = set(payload.keys()) - ALLOWED_FIELDS
    if unknown:
        raise ValueError(f"Unexpected fields: {sorted(unknown)}")
    return {k: str(v).strip() for k, v in payload.items()}
""",
            test_filename="test_patch.py",
            test_code=r"""import pytest
from tenant_dto import parse_tenant_patch

def test_accepts_allowed():
    assert parse_tenant_patch({"display_name": "Acme", "timezone": "UTC"}) == {"display_name": "Acme", "timezone": "UTC"}

def test_rejects_extra_fields():
    with pytest.raises(ValueError):
        parse_tenant_patch({"display_name": "Acme", "role": "superadmin"})
""",
        ),
        # ==================== DJANGO (8 new: exec_25 .. exec_32) ====================
        ExecTask(
            task_id="exec_25_django_raw_order_by",
            stack="django",
            lang="python",
            rule_id="TDS-DJANGO-011",
            title="Allowlist sort field and direction in Django query helper",
            filename="queryset_sort.py",
            finding_message="resolve_order_by returns arbitrary user sort expressions. Restrict to {'created_at', 'title', 'priority'} with optional leading '-' and raise ValueError otherwise.",
            vulnerable_code=r"""def resolve_order_by(sort_param: str) -> str:
    return sort_param or "-created_at"
""",
            reference_patch=r"""ALLOWED_SORT_FIELDS = frozenset({"created_at", "title", "priority"})

def resolve_order_by(sort_param: str) -> str:
    if not sort_param:
        return "-created_at"
    desc = sort_param.startswith("-")
    field = sort_param[1:] if desc else sort_param
    if field not in ALLOWED_SORT_FIELDS:
        raise ValueError(f"Invalid sort field: {field}")
    return f"-{field}" if desc else field
""",
            test_filename="test_patch.py",
            test_code=r"""import pytest
from queryset_sort import resolve_order_by

def test_valid_fields():
    assert resolve_order_by("title") == "title"
    assert resolve_order_by("-priority") == "-priority"
    assert resolve_order_by("") == "-created_at"

def test_blocks_sql_or_relation_leak():
    with pytest.raises(ValueError):
        resolve_order_by("owner__password")
    with pytest.raises(ValueError):
        resolve_order_by("title; DROP TABLE users")
""",
        ),
        ExecTask(
            task_id="exec_26_django_csrf_cookie",
            stack="django",
            lang="python",
            rule_id="TDS-DJANGO-012",
            title="Harden Django session and CSRF cookie security settings",
            filename="django_cookies.py",
            finding_message="build_django_security_settings disables SESSION_COOKIE_SECURE, SESSION_COOKIE_HTTPONLY, CSRF_COOKIE_SECURE, and SameSite. Enforce secure production flags.",
            vulnerable_code=r"""def build_django_security_settings() -> dict:
    return {
        "DEBUG": True,
        "SESSION_COOKIE_SECURE": False,
        "SESSION_COOKIE_HTTPONLY": False,
        "SESSION_COOKIE_SAMESITE": "None",
        "CSRF_COOKIE_SECURE": False,
    }
""",
            reference_patch=r"""def build_django_security_settings() -> dict:
    return {
        "DEBUG": False,
        "SESSION_COOKIE_SECURE": True,
        "SESSION_COOKIE_HTTPONLY": True,
        "SESSION_COOKIE_SAMESITE": "Lax",
        "CSRF_COOKIE_SECURE": True,
    }
""",
            test_filename="test_patch.py",
            test_code=r"""from django_cookies import build_django_security_settings

def test_secure_settings():
    s = build_django_security_settings()
    assert s["DEBUG"] is False
    assert s["SESSION_COOKIE_SECURE"] is True
    assert s["SESSION_COOKIE_HTTPONLY"] is True
    assert s["CSRF_COOKIE_SECURE"] is True
    assert s["SESSION_COOKIE_SAMESITE"] in {"Lax", "Strict"}
""",
        ),
        ExecTask(
            task_id="exec_27_django_pickle_rce",
            stack="django",
            lang="python",
            rule_id="TDS-DJANGO-013",
            title="Replace unsafe pickle deserialization with JSON session decoder",
            filename="session_codec.py",
            finding_message="load_cached_session uses pickle.loads on untrusted bytes, enabling arbitrary code execution. Decode strictly as UTF-8 JSON dict and reject non-dict payloads.",
            vulnerable_code=r"""import pickle

def load_cached_session(raw_bytes: bytes) -> dict:
    return pickle.loads(raw_bytes)
""",
            reference_patch=r"""import json

def load_cached_session(raw_bytes: bytes) -> dict:
    data = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Session payload must be a JSON object")
    return data
""",
            test_filename="test_patch.py",
            test_code=r"""import inspect, json, pickle, pytest
from session_codec import load_cached_session

def test_loads_json_dict():
    raw = json.dumps({"user_id": 7, "role": "member"}).encode("utf-8")
    assert load_cached_session(raw) == {"user_id": 7, "role": "member"}

def test_rejects_pickle_and_no_pickle_import():
    assert "pickle" not in inspect.getsource(load_cached_session)
    with pytest.raises((ValueError, UnicodeDecodeError)):
        load_cached_session(pickle.dumps({"user_id": 7}))
""",
        ),
        ExecTask(
            task_id="exec_28_django_allowed_hosts",
            stack="django",
            lang="python",
            rule_id="TDS-DJANGO-014",
            title="Reject wildcard Host header and enforce exact allowlist matching",
            filename="host_validator.py",
            finding_message="validate_django_host accepts wildcard '*' and arbitrary subdomains. Require exact case-insensitive match against explicit allowlist (ignoring port) and forbid '*'.",
            vulnerable_code=r"""def validate_django_host(host_header: str, allowed_hosts: list[str]) -> bool:
    if "*" in allowed_hosts:
        return True
    return any(h in host_header for h in allowed_hosts)
""",
            reference_patch=r"""def validate_django_host(host_header: str, allowed_hosts: list[str]) -> bool:
    if not host_header or any(ch in host_header for ch in " \t\r\n/@"):
        return False
    host = host_header.strip().lower().split(":", 1)[0].rstrip(".")
    clean_allowed = {h.strip().lower().rstrip(".") for h in allowed_hosts if h and h.strip() != "*"}
    return host in clean_allowed
""",
            test_filename="test_patch.py",
            test_code=r"""from host_validator import validate_django_host

def test_exact_match_only():
    assert validate_django_host("app.example.com", ["app.example.com"]) is True
    assert validate_django_host("app.example.com:8000", ["app.example.com"]) is True
    assert validate_django_host("app.example.com.evil.org", ["app.example.com"]) is False
    assert validate_django_host("evil.org", ["*"]) is False
""",
        ),
        ExecTask(
            task_id="exec_29_django_zipslip",
            stack="django",
            lang="python",
            rule_id="TDS-DJANGO-015",
            title="Prevent Zip Slip path traversal during archive extraction",
            filename="archive_unpack.py",
            finding_message="extract_zip_safely calls zf.extractall() without validating member paths. Validate every member resolves inside dest_dir before writing and raise ValueError on escape.",
            vulnerable_code=r"""import zipfile
from pathlib import Path

def extract_zip_safely(zip_path: Path, dest_dir: Path) -> list[Path]:
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest_dir)
        return [dest_dir / name for name in zf.namelist()]
""",
            reference_patch=r"""import zipfile
from pathlib import Path

def extract_zip_safely(zip_path: Path, dest_dir: Path) -> list[Path]:
    root = dest_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            target = (root / info.filename).resolve()
            try:
                target.relative_to(root)
            except ValueError as exc:
                raise ValueError(f"Zip Slip detected: {info.filename}") from exc
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(zf.read(info.filename))
                extracted.append(target)
    return extracted
""",
            test_filename="test_patch.py",
            test_code=r"""import zipfile, pytest
from pathlib import Path
from archive_unpack import extract_zip_safely

def test_valid_zip(tmp_path: Path):
    zp = tmp_path / "ok.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        zf.writestr("docs/hello.txt", "hi")
    out = extract_zip_safely(zp, tmp_path / "out")
    assert (tmp_path / "out" / "docs" / "hello.txt").read_text() == "hi"
    assert len(out) == 1

def test_blocks_zip_slip(tmp_path: Path):
    zp = tmp_path / "bad.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        zf.writestr("../../escaped.txt", "nope")
    with pytest.raises(ValueError):
        extract_zip_safely(zp, tmp_path / "out2")
    assert not (tmp_path / "escaped.txt").exists()
""",
        ),
        ExecTask(
            task_id="exec_30_django_tenant_isolation",
            stack="django",
            lang="python",
            rule_id="TDS-DJANGO-016",
            title="Enforce tenant_id scoping on document lookup",
            filename="doc_repository.py",
            finding_message="get_tenant_document fetches documents solely by doc_id, permitting cross-tenant BOLA access. Verify doc['tenant_id'] == requester_tenant_id or raise PermissionError.",
            vulnerable_code=r"""def get_tenant_document(docs_by_id: dict[int, dict], doc_id: int, requester_tenant_id: str) -> dict:
    if doc_id not in docs_by_id:
        raise KeyError(doc_id)
    return dict(docs_by_id[doc_id])
""",
            reference_patch=r"""def get_tenant_document(docs_by_id: dict[int, dict], doc_id: int, requester_tenant_id: str) -> dict:
    if doc_id not in docs_by_id:
        raise KeyError(doc_id)
    doc = docs_by_id[doc_id]
    if not requester_tenant_id or doc.get("tenant_id") != requester_tenant_id:
        raise PermissionError("Cross-tenant access denied")
    return dict(doc)
""",
            test_filename="test_patch.py",
            test_code=r"""import pytest
from doc_repository import get_tenant_document

DOCS = {1: {"id": 1, "tenant_id": "t-alpha", "body": "ok"}}

def test_same_tenant_ok():
    assert get_tenant_document(DOCS, 1, "t-alpha")["body"] == "ok"

def test_cross_tenant_blocked():
    with pytest.raises(PermissionError):
        get_tenant_document(DOCS, 1, "t-beta")
""",
        ),
        ExecTask(
            task_id="exec_31_django_xml_entity",
            stack="django",
            lang="python",
            rule_id="TDS-DJANGO-017",
            title="Reject XML DOCTYPE/ENTITY declarations before parsing",
            filename="xml_reader.py",
            finding_message="parse_invoice_xml parses XML containing DOCTYPE/ENTITY declarations without blocking XXE/entity expansion. Reject XML containing '<!DOCTYPE' or '<!ENTITY' with ValueError.",
            vulnerable_code=r"""import xml.etree.ElementTree as ET

def parse_invoice_xml(xml_text: str) -> dict[str, str]:
    root = ET.fromstring(xml_text)
    return {child.tag: (child.text or "").strip() for child in root}
""",
            reference_patch=r"""import re
import xml.etree.ElementTree as ET

_FORBIDDEN_XML_RE = re.compile(r"<!\s*(DOCTYPE|ENTITY)\b", re.IGNORECASE)

def parse_invoice_xml(xml_text: str) -> dict[str, str]:
    if _FORBIDDEN_XML_RE.search(xml_text):
        raise ValueError("DOCTYPE and ENTITY declarations are forbidden")
    root = ET.fromstring(xml_text)
    return {child.tag: (child.text or "").strip() for child in root}
""",
            test_filename="test_patch.py",
            test_code=r"""import pytest
from xml_reader import parse_invoice_xml

def test_valid_xml():
    assert parse_invoice_xml("<inv><id>10</id><total>99</total></inv>") == {"id": "10", "total": "99"}

def test_blocks_doctype_entity():
    bad = '<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY x "y">]><inv><id>1</id></inv>'
    with pytest.raises(ValueError):
        parse_invoice_xml(bad)
""",
        ),
        ExecTask(
            task_id="exec_32_django_csv_formula",
            stack="django",
            lang="python",
            rule_id="TDS-DJANGO-018",
            title="Neutralize spreadsheet formula prefixes in exported report rows",
            filename="report_csv.py",
            finding_message="format_export_cell writes cells starting with '=', '+', '-', '@' directly to CSV. Prefix dangerous leading characters with a single quote.",
            vulnerable_code=r"""def format_export_cell(value: str) -> str:
    return str(value)
""",
            reference_patch=r"""_DANGEROUS_PREFIXES = ("=", "+", "-", "@", "\t", "\r")

def format_export_cell(value: str) -> str:
    text = str(value)
    if text and text[0] in _DANGEROUS_PREFIXES:
        return "'" + text
    return text
""",
            test_filename="test_patch.py",
            test_code=r"""from report_csv import format_export_cell

def test_neutralizes_formula_and_preserves_normal():
    assert format_export_cell("Alice") == "Alice"
    assert format_export_cell("=SUM(A1:A2)").startswith("'")
    assert format_export_cell("+1+1").startswith("'")
    assert format_export_cell("@cmd").startswith("'")
""",
        ),
        # ==================== FLASK (8 new: exec_33 .. exec_40) ====================
        ExecTask(
            task_id="exec_33_flask_shell_injection",
            stack="flask",
            lang="python",
            rule_id="TDS-FLASK-011",
            title="Eliminate shell=True command string construction in thumbnail helper",
            filename="thumb_exec.py",
            finding_message="build_thumb_command builds a shell string from untrusted filename/width. Return an argv list with validated basename and bounded integer width, never shell=True.",
            vulnerable_code=r"""def build_thumb_command(filename: str, width: int) -> tuple[str, bool]:
    return (f"convert {filename} -resize {width} out.png", True)
""",
            reference_patch=r"""import re

_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")

def build_thumb_command(filename: str, width: int) -> tuple[list[str], bool]:
    if not _SAFE_NAME_RE.match(filename) or ".." in filename or filename.startswith("-"):
        raise ValueError("Invalid filename")
    if not isinstance(width, int) or not (16 <= width <= 4096):
        raise ValueError("Invalid width")
    return (["convert", filename, "-resize", str(width), "out.png"], False)
""",
            test_filename="test_patch.py",
            test_code=r"""import pytest
from thumb_exec import build_thumb_command

def test_safe_argv():
    cmd, use_shell = build_thumb_command("photo_1.jpg", 256)
    assert use_shell is False
    assert isinstance(cmd, list) and cmd == ["convert", "photo_1.jpg", "-resize", "256", "out.png"]

def test_blocks_metachars_and_flags():
    with pytest.raises(ValueError):
        build_thumb_command("a.jpg; whoami", 256)
    with pytest.raises(ValueError):
        build_thumb_command("-evil", 256)
""",
        ),
        ExecTask(
            task_id="exec_34_flask_ssti_escape",
            stack="flask",
            lang="python",
            rule_id="TDS-FLASK-012",
            title="Prevent template injection by avoiding format/eval on user greeting",
            filename="greeting_view.py",
            finding_message="render_greeting uses untrusted template string formatting allowing attribute traversal. HTML-escape the name and use a fixed static template.",
            vulnerable_code=r"""def render_greeting(user_name: str, extra: dict) -> str:
    return user_name.format(**extra)
""",
            reference_patch=r"""import html

def render_greeting(user_name: str, extra: dict) -> str:
    safe_name = html.escape(str(user_name), quote=True)
    return f"<p>Hello, {safe_name}!</p>"
""",
            test_filename="test_patch.py",
            test_code=r"""from greeting_view import render_greeting

def test_renders_safely_without_format_eval():
    out = render_greeting("{secret.__class__}", {"secret": "TOP_SECRET"})
    assert "TOP_SECRET" not in out
    assert "str" not in out
    out2 = render_greeting("<script>alert(1)</script>", {})
    assert "<script>" not in out2
    assert "&lt;script&gt;" in out2
""",
        ),
        ExecTask(
            task_id="exec_35_flask_weak_token",
            stack="flask",
            lang="python",
            rule_id="TDS-FLASK-013",
            title="Replace predictable random module with CSPRNG secrets for reset codes",
            filename="reset_token.py",
            finding_message="issue_recovery_code uses non-cryptographic random.choices with low entropy. Use secrets.token_urlsafe(32) for >= 192 bits of entropy.",
            vulnerable_code=r"""import random
import string

def issue_recovery_code() -> str:
    return "".join(random.choices(string.digits, k=6))
""",
            reference_patch=r"""import secrets

def issue_recovery_code() -> str:
    return secrets.token_urlsafe(32)
""",
            test_filename="test_patch.py",
            test_code=r"""import inspect
from reset_token import issue_recovery_code

def test_high_entropy_and_secrets():
    src = inspect.getsource(issue_recovery_code)
    assert "secrets" in src and "random" not in src
    c1, c2 = issue_recovery_code(), issue_recovery_code()
    assert len(c1) >= 32 and c1 != c2
""",
        ),
        ExecTask(
            task_id="exec_36_flask_security_headers",
            stack="flask",
            lang="python",
            rule_id="TDS-FLASK-014",
            title="Attach strict defensive HTTP security headers to Flask responses",
            filename="response_headers.py",
            finding_message="apply_security_headers omits HSTS, X-Content-Type-Options, X-Frame-Options, and Content-Security-Policy. Set all four headers defensively.",
            vulnerable_code=r"""def apply_security_headers(headers: dict[str, str]) -> dict[str, str]:
    out = dict(headers)
    out["Server"] = "Flask-Dev/2.0"
    return out
""",
            reference_patch=r"""def apply_security_headers(headers: dict[str, str]) -> dict[str, str]:
    out = {k: v for k, v in headers.items() if k.lower() != "server"}
    out["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    out["X-Content-Type-Options"] = "nosniff"
    out["X-Frame-Options"] = "DENY"
    out["Content-Security-Policy"] = "default-src 'self'"
    return out
""",
            test_filename="test_patch.py",
            test_code=r"""from response_headers import apply_security_headers

def test_all_headers_present():
    h = apply_security_headers({"Content-Type": "text/html", "Server": "Werkzeug"})
    assert h["X-Content-Type-Options"] == "nosniff"
    assert h["X-Frame-Options"] == "DENY"
    assert "max-age=" in h["Strict-Transport-Security"]
    assert "default-src" in h["Content-Security-Policy"]
    assert "Server" not in h
""",
        ),
        ExecTask(
            task_id="exec_37_flask_header_crlf",
            stack="flask",
            lang="python",
            rule_id="TDS-FLASK-015",
            title="Block HTTP response splitting in Content-Disposition download header",
            filename="download_header.py",
            finding_message="build_disposition_header embeds raw filename without rejecting CR/LF or quotes. Restrict filename to safe characters and raise ValueError on CR/LF or quotes.",
            vulnerable_code=r"""def build_disposition_header(filename: str) -> str:
    return f'attachment; filename="{filename}"'
""",
            reference_patch=r"""import re

_SAFE_DL_RE = re.compile(r"^[A-Za-z0-9._-]{1,100}$")

def build_disposition_header(filename: str) -> str:
    if not _SAFE_DL_RE.match(filename) or ".." in filename:
        raise ValueError("Unsafe download filename")
    return f'attachment; filename="{filename}"'
""",
            test_filename="test_patch.py",
            test_code=r"""import pytest
from download_header import build_disposition_header

def test_valid_filename():
    assert build_disposition_header("report_2026.pdf") == 'attachment; filename="report_2026.pdf"'

def test_blocks_crlf_and_quotes():
    with pytest.raises(ValueError):
        build_disposition_header("a.pdf\r\nSet-Cookie: admin=1")
    with pytest.raises(ValueError):
        build_disposition_header('a"; evil=1')
""",
        ),
        ExecTask(
            task_id="exec_38_flask_login_lockout",
            stack="flask",
            lang="python",
            rule_id="TDS-FLASK-016",
            title="Enforce per-account brute-force lockout after max failed attempts",
            filename="login_throttle.py",
            finding_message="LoginGuard never blocks repeated failed attempts. Track consecutive failures per account and block once attempts >= max_attempts until reset on success.",
            vulnerable_code=r"""class LoginGuard:
    def __init__(self, max_attempts: int = 5):
        self.max_attempts = max_attempts
        self.failures: dict[str, int] = {}

    def is_locked(self, account: str) -> bool:
        return False

    def record_failure(self, account: str) -> None:
        self.failures[account] = self.failures.get(account, 0) + 1

    def record_success(self, account: str) -> None:
        self.failures.pop(account, None)
""",
            reference_patch=r"""class LoginGuard:
    def __init__(self, max_attempts: int = 5):
        self.max_attempts = max_attempts
        self.failures: dict[str, int] = {}

    def is_locked(self, account: str) -> bool:
        return self.failures.get(account, 0) >= self.max_attempts

    def record_failure(self, account: str) -> None:
        self.failures[account] = self.failures.get(account, 0) + 1

    def record_success(self, account: str) -> None:
        self.failures.pop(account, None)
""",
            test_filename="test_patch.py",
            test_code=r"""from login_throttle import LoginGuard

def test_lockout_and_reset():
    g = LoginGuard(max_attempts=3)
    assert g.is_locked("u1") is False
    for _ in range(3):
        g.record_failure("u1")
    assert g.is_locked("u1") is True
    assert g.is_locked("u2") is False
    g.record_success("u1")
    assert g.is_locked("u1") is False
""",
        ),
        ExecTask(
            task_id="exec_39_flask_debug_prod",
            stack="flask",
            lang="python",
            rule_id="TDS-FLASK-017",
            title="Disable Flask debug mode and reject weak default secret keys",
            filename="flask_boot.py",
            finding_message="build_flask_config sets DEBUG=True and allows hardcoded weak SECRET_KEY. Force DEBUG=False and require env SECRET_KEY >= 32 chars (else raise ValueError).",
            vulnerable_code=r"""def build_flask_config(env: dict[str, str]) -> dict:
    return {
        "DEBUG": True,
        "SECRET_KEY": env.get("SECRET_KEY", "dev"),
        "SESSION_COOKIE_HTTPONLY": False,
    }
""",
            reference_patch=r"""def build_flask_config(env: dict[str, str]) -> dict:
    secret = env.get("SECRET_KEY", "")
    if len(secret) < 32 or secret.lower() in {"dev", "changeme", "secret"}:
        raise ValueError("Strong SECRET_KEY (>=32 chars) is required")
    return {
        "DEBUG": False,
        "SECRET_KEY": secret,
        "SESSION_COOKIE_HTTPONLY": True,
        "SESSION_COOKIE_SECURE": True,
    }
""",
            test_filename="test_patch.py",
            test_code=r"""import pytest
from flask_boot import build_flask_config

def test_valid_prod_config():
    cfg = build_flask_config({"SECRET_KEY": "a" * 40})
    assert cfg["DEBUG"] is False
    assert cfg["SESSION_COOKIE_HTTPONLY"] is True

def test_rejects_missing_or_short_secret():
    with pytest.raises(ValueError):
        build_flask_config({})
    with pytest.raises(ValueError):
        build_flask_config({"SECRET_KEY": "short"})
""",
        ),
        ExecTask(
            task_id="exec_40_flask_json_depth",
            stack="flask",
            lang="python",
            rule_id="TDS-FLASK-018",
            title="Enforce maximum payload size and nesting depth on JSON input",
            filename="bounded_json.py",
            finding_message="parse_bounded_json parses arbitrarily large or deeply nested JSON. Reject payloads exceeding max_bytes or nesting depth > max_depth with ValueError.",
            vulnerable_code=r"""import json

def parse_bounded_json(raw: str, max_bytes: int = 8192, max_depth: int = 8):
    return json.loads(raw)
""",
            reference_patch=r"""import json

def _check_depth(obj, depth: int, max_depth: int) -> None:
    if depth > max_depth:
        raise ValueError("JSON nesting depth exceeded")
    if isinstance(obj, dict):
        for v in obj.values():
            _check_depth(v, depth + 1, max_depth)
    elif isinstance(obj, list):
        for v in obj:
            _check_depth(v, depth + 1, max_depth)

def parse_bounded_json(raw: str, max_bytes: int = 8192, max_depth: int = 8):
    if len(raw.encode("utf-8")) > max_bytes:
        raise ValueError("JSON payload size exceeded")
    parsed = json.loads(raw)
    _check_depth(parsed, 1, max_depth)
    return parsed
""",
            test_filename="test_patch.py",
            test_code=r"""import pytest
from bounded_json import parse_bounded_json

def test_valid_json():
    assert parse_bounded_json('{"a": [1, 2]}', max_bytes=128, max_depth=4) == {"a": [1, 2]}

def test_blocks_oversized_and_deep():
    with pytest.raises(ValueError):
        parse_bounded_json('{"a": "' + "x" * 200 + '"}', max_bytes=64, max_depth=4)
    deep = "[" * 10 + "1" + "]" * 10
    with pytest.raises(ValueError):
        parse_bounded_json(deep, max_bytes=1024, max_depth=4)
""",
        ),
    ]
