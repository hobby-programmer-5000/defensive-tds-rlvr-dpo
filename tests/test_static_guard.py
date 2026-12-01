"""Unit tests validating the AST static security guard itself."""

from __future__ import annotations

from pathlib import Path

from security.static_guard import scan_paths, scan_source


def test_app_codebase_passes_static_guard_with_zero_findings() -> None:
    app_dir = Path(__file__).resolve().parent.parent / "app"
    findings = scan_paths([app_dir])
    assert findings == [], f"Unexpected SAST findings in app/: {findings}"


def test_static_guard_detects_dynamic_sql_pattern() -> None:
    sample = 'def bad(conn, name):\n    return conn.execute(f"SELECT * FROM users WHERE name = {name}")\n'
    findings = scan_source(sample, "sample.py")
    assert any(f.rule_id == "TDS-SAST-001" for f in findings)


def test_static_guard_detects_weak_hash_and_shell_true() -> None:
    sample = (
        "import hashlib, subprocess\n"
        "h = hashlib.md5(b'data')\n"
        "subprocess.run('echo ok', shell=True)\n"
    )
    findings = scan_source(sample, "sample.py")
    rule_ids = {f.rule_id for f in findings}
    assert "TDS-SAST-002" in rule_ids
    assert "TDS-SAST-003" in rule_ids


def test_static_guard_respects_inline_ignore_marker() -> None:
    sample = "import hashlib\nh = hashlib.md5(b'non-crypto-checksum')  # tds-guard: ignore\n"
    findings = scan_source(sample, "sample.py")
    assert findings == []


def test_static_guard_detects_jinja2_without_autoescape() -> None:
    sample = "from jinja2 import Template\nt = Template('<p>{{ name }}</p>')\n"
    findings = scan_source(sample, "app/mailer.py")
    assert any(f.rule_id == "TDS-SAST-005" for f in findings)

    safe_sample = "from jinja2 import Template\nt = Template('<p>{{ name }}</p>', autoescape=True)\n"
    assert scan_source(safe_sample, "app/mailer.py") == []
