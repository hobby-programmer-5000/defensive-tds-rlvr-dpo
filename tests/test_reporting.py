"""Unit and defensive security tests for HTML report generator and live dashboard server."""

from __future__ import annotations

from fastapi.testclient import TestClient

from reporting.dashboard_server import dashboard_app
from reporting.html_report import (
    compute_posture_score,
    deduplicate_findings,
    render_html_report,
    render_safe_markdown,
)


def test_deduplicate_merges_overlapping_sast_and_bandit_rules() -> None:
    raw = [
        {"source": "AST-SAST", "rule_id": "TDS-SAST-006", "severity": "LOW", "file": "utils.py:40", "message": "assert in non-test code"},
        {"source": "BANDIT", "rule_id": "B101", "severity": "LOW", "file": "utils.py:40", "message": "Use of assert detected"},
        {"source": "AST-SAST", "rule_id": "TDS-SAST-005", "severity": "HIGH", "file": "utils.py:29", "message": "Jinja2 autoescape missing"},
    ]
    deduped, merged_count = deduplicate_findings(raw)
    assert merged_count == 1
    assert len(deduped) == 2
    assert any(
        f["source"] == "AST-SAST + BANDIT" and f["rule_id"] == "TDS-SAST-006 / B101"
        for f in deduped
    )


def test_render_safe_markdown_formats_and_neutralizes_xss() -> None:
    md = "### 요약\n- **강점**: `utils.py` 점검\n- <img src=x onerror=alert(1)>"
    rendered = render_safe_markdown(md)
    assert "<h4>요약</h4>" in rendered
    assert "<strong>강점</strong>" in rendered
    assert "<code>utils.py</code>" in rendered
    assert "<img" not in rendered
    assert "&lt;img src=x onerror=alert(1)&gt;" in rendered


def test_render_safe_markdown_strips_outer_fence_protects_code_stars_and_renders_tables() -> None:
    # 1. Unclosed outer ```markdown wrapper must not trap headings/lists in <pre>
    wrapped = "```markdown\n# 종합 보안 평가\n- `foo(**kwargs)` 와 **강조**\n\n| ColA | ColB |\n| :--- | :--- |\n| `a` | **b** |\n"
    rendered = render_safe_markdown(wrapped)
    assert not rendered.lstrip().startswith('<pre class="md-code">')
    assert "<h3>종합 보안 평가</h3>" in rendered
    assert "<code>foo(**kwargs)</code>" in rendered
    assert "<strong>강조</strong>" in rendered
    assert '<table class="md-table">' in rendered
    assert "<th>ColA</th>" in rendered


def test_html_report_sanitizes_absolute_paths_zero_bars_print_css_and_combined_filter() -> None:
    sample_audit = {
        "target": r"C:\Users\secretuser\private\myrepo\backend",
        "sast_findings": [],
        "bandit_findings": [],
        "fastapi_policy_audit": {
            "files_scanned": 2,
            "tier_counts": {"admin_only": 1, "owner_scoped": 0, "authenticated": 1, "public": 1},
            "security_headers_detected": ["x-frame-options"],
            "policy_findings": [],
            "admin_only_routes": [],
            "owner_scoped_routes": [],
            "authenticated_routes": [],
            "public_routes": [],
        },
    }
    doc = render_html_report(sample_audit)
    assert r"C:\Users\secretuser" not in doc
    assert "myrepo/backend" in doc
    assert 'class="bar-fill zero"' in doc
    assert "max-height: none !important" in doc
    assert ".donut-total { fill: #0f172a; }" in doc
    assert "applyTableFilter" in doc


def test_posture_score_and_grades() -> None:
    assert compute_posture_score([]) == (100, "A")
    score, grade = compute_posture_score(
        [{"severity": "HIGH"}, {"severity": "MEDIUM"}, {"severity": "LOW"}]
    )
    assert score == 73
    assert grade == "C"


def test_html_report_is_self_contained_and_escapes_html() -> None:
    sample_audit = {
        "target": "sample/<script>alert(1)</script>",
        "sast_findings": [
            {
                "rule_id": "TDS-SAST-005",
                "severity": "HIGH",
                "file": "utils.py",
                "line": 29,
                "message": "Unsafe <b>tag</b>",
            }
        ],
        "bandit_findings": [],
        "fastapi_policy_audit": {
            "files_scanned": 3,
            "tier_counts": {"admin_only": 1, "owner_scoped": 1, "authenticated": 2, "public": 1},
            "security_headers_detected": [],
            "policy_findings": [],
            "admin_only_routes": [],
            "owner_scoped_routes": [],
            "public_routes": [],
        },
    }
    doc = render_html_report(sample_audit)
    assert "<!DOCTYPE html>" in doc
    assert "https://cdn" not in doc.lower()
    assert "<script>alert(1)</script>" not in doc
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in doc
    assert "Unsafe &lt;b&gt;tag&lt;/b&gt;" in doc


def test_dashboard_routes_headers_and_path_traversal_guard() -> None:
    with TestClient(dashboard_app, base_url="http://127.0.0.1") as client:
        home = client.get("/")
        assert home.status_code == 200
        assert home.headers.get("x-content-type-options") == "nosniff"
        assert home.headers.get("x-frame-options") == "DENY"
        assert "Defensive TDS Live Dashboard" in home.text

        # Live audit against safe local app/
        audit_resp = client.post("/api/audit", json={"repo_path": "app", "stack": "fastapi"})
        assert audit_resp.status_code == 200
        assert audit_resp.json()["status"] == "ok"

        # Path traversal attempt outside workspace must be rejected with 400
        bad_resp = client.post("/api/audit", json={"repo_path": "../../Windows", "stack": "auto"})
        assert bad_resp.status_code == 400

        # A foreign Host header (DNS rebinding) and a cross-origin write (CSRF) must be refused
        assert client.get("/", headers={"host": "evil.example"}).status_code == 400
        audit_body = {"repo_path": "app", "stack": "fastapi"}
        assert client.post("/api/audit", json=audit_body, headers={"origin": "http://evil.example"}).status_code == 403
        assert client.post("/api/audit", json=audit_body, headers={"origin": "http://127.0.0.1"}).status_code == 200

        # Standalone HTML export download endpoint
        export_resp = client.get("/api/export/html")
        assert export_resp.status_code == 200
        assert "attachment; filename=\"defensive_tds_report.html\"" in export_resp.headers.get(
            "content-disposition", ""
        )
        assert "<!DOCTYPE html>" in export_resp.text
