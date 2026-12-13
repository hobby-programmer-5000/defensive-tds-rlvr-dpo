"""Offline unit tests for v2 Defensive TDS extensions ($0, zero paid API calls).

Covers:
  - Secret & Credential Leak Guard (`security/secret_guard.py`)
  - Dependency & Supply-Chain Guard + SBOM (`security/dependency_guard.py`)
  - OASIS SARIF 2.1.0 Exporter (`reporting/sarif_export.py`)
  - 4-Stack Deterministic Defensive Test Generator (`generator/multistack_test_generator.py`)
  - HTML Report RLAIF/DPO Alignment Panel & Live Dashboard `/api/export/sarif`
  - Unified `tds` CLI (`cli/main.py`)
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from cli.main import main as tds_main
from generator.multistack_test_generator import generate_multistack_tests
from reporting.dashboard_server import dashboard_app
from reporting.html_report import collect_rlaif_artifacts, render_html_report
from reporting.sarif_export import build_sarif_document, export_sarif
from security.dependency_guard import audit_dependencies
from security.secret_guard import scan_paths_for_secrets, scan_text_for_secrets

ROOT = Path(__file__).resolve().parent.parent


def test_secret_guard_detects_all_rules_and_masks_raw_values():
    # Assemble synthetic secrets dynamically so scanners never confuse test fixtures for live keys
    pem_line = "-----BEGIN " + "RSA PRIVATE KEY-----"
    aws_tok = "AKIA" + "Z9X8Y7W6V5U4T3S2"
    dsn_line = 'DB_URL = "postgresql://admin:Sup3rR3alP4ss99@db.internal:5432/prod"'
    high_ent = 'JWT_SECRET = "9fK2mP8qR4vW7xZ1bN5cT0hJ6yL3dG8s"'
    safe_placeholder = 'API_KEY = "changethis-placeholder-value-123456"'
    ignored_line = 'SECRET_KEY = "9fK2mP8qR4vW7xZ1bN5cT0hJ6yL3dG8s"  # tds-secret: ignore'

    buf = "\n".join([pem_line, f'AWS_KEY = "{aws_tok}"', dsn_line, high_ent, safe_placeholder, ignored_line])
    findings = scan_text_for_secrets(buf, "app/config.py")
    rule_ids = {f.rule_id for f in findings}

    assert rule_ids == {"TDS-SECRET-001", "TDS-SECRET-002", "TDS-SECRET-003", "TDS-SECRET-004"}
    for f in findings:
        assert aws_tok not in f.message
        assert aws_tok not in f.masked_preview
        assert "Sup3rR3alP4ss99" not in f.masked_preview
        assert "****" in f.masked_preview


def test_first_party_codebase_passes_secret_guard_with_zero_high_findings():
    pkg_dirs = [ROOT / p for p in ("app", "sandbox", "security", "reviewer", "generator", "reporting", "rlaif", "cli")]
    findings = scan_paths_for_secrets(pkg_dirs)
    high_findings = [f for f in findings if f.severity == "HIGH"]
    assert high_findings == []


def test_dependency_guard_detects_vulnerable_unpinned_insecure_and_missing_lockfile(tmp_path: Path):
    (tmp_path / "requirements.txt").write_text(
        "\n".join(
            [
                "--trusted-host insecure.local",
                "requests",
                "pycrypto==2.6.1",
                "PyYAML==5.3.1",
                "fastapi>=0.115.0",
            ]
        ),
        encoding="utf-8",
    )
    (tmp_path / "package.json").write_text(
        json.dumps({"dependencies": {"express": "4.18.2", "helmet": "*"}}),
        encoding="utf-8",
    )
    (tmp_path / "pom.xml").write_text(
        """<project>
          <parent>
            <groupId>org.springframework.boot</groupId>
            <artifactId>spring-boot-starter-parent</artifactId>
            <version>2.7.18</version>
          </parent>
        </project>""",
        encoding="utf-8",
    )

    rep = audit_dependencies(tmp_path)
    rule_ids = {f.rule_id for f in rep.findings}
    assert {"TDS-DEP-001", "TDS-DEP-002", "TDS-DEP-003", "TDS-DEP-004"} <= rule_ids
    assert len(rep.components) >= 6
    ecosystems = {c.ecosystem for c in rep.components}
    assert ecosystems == {"python", "npm", "maven"}


def test_sarif_exporter_produces_valid_sarif_210_with_sanitized_uris(tmp_path: Path):
    payload = {
        "target": r"C:\Users\secretuser\workspace\demo",
        "sast_findings": [
            {
                "rule_id": "TDS-SAST-005",
                "severity": "HIGH",
                "file": r"C:\Users\secretuser\workspace\demo\app\utils.py",
                "line": 29,
                "message": "Jinja2 Template() missing autoescape=True.",
            }
        ],
        "secret_findings": [
            {
                "rule_id": "TDS-SECRET-002",
                "severity": "HIGH",
                "file": "app/settings.py",
                "line": 10,
                "message": "Hardcoded token detected.",
            }
        ],
        "dependency_findings": [
            {
                "rule_id": "TDS-DEP-003",
                "severity": "LOW",
                "file": "pyproject.toml",
                "line": 1,
                "message": "Missing lockfile.",
            }
        ],
    }

    sarif_path = tmp_path / "out.sarif.json"
    doc = export_sarif(payload, sarif_path)
    assert sarif_path.exists()
    assert doc["version"] == "2.1.0"
    assert "sarif-2.1.0" in doc["$schema"]

    run = doc["runs"][0]
    assert len(run["results"]) == 3
    levels = {r["ruleId"]: r["level"] for r in run["results"]}
    assert levels == {"TDS-SAST-005": "error", "TDS-SECRET-002": "error", "TDS-DEP-003": "note"}

    first_uri = run["results"][0]["locations"][0]["physicalLocation"]["artifactLocation"]["uri"]
    assert "secretuser" not in first_uri
    assert "\\" not in first_uri


def test_multistack_test_generator_supports_all_four_stacks(tmp_path: Path):
    # 1. Express / NestJS
    exp_dir = tmp_path / "exp"
    exp_dir.mkdir()
    (exp_dir / "package.json").write_text('{"dependencies":{"express":"^4.19.2"}}', encoding="utf-8")
    (exp_dir / "app.ts").write_text(
        "import express from 'express';\n"
        "const app = express();\n"
        "app.get('/items/:id', verifyToken, (req, res) => res.json({}));\n",
        encoding="utf-8",
    )
    st, fname, code = generate_multistack_tests(exp_dir, out_path=tmp_path / "out_exp")
    assert st == "express_nestjs"
    assert fname.endswith("defensive_tds.spec.ts")
    assert 'import request from "supertest"' in code
    assert "/items/1" in code

    # 2. Django / DRF
    dj_dir = tmp_path / "dj"
    dj_dir.mkdir()
    (dj_dir / "manage.py").write_text("# django manage", encoding="utf-8")
    (dj_dir / "views.py").write_text(
        "from rest_framework.permissions import IsAuthenticated\n"
        "class OrderView:\n"
        "    permission_classes = [IsAuthenticated]\n",
        encoding="utf-8",
    )
    st_dj, fname_dj, code_dj = generate_multistack_tests(dj_dir)
    assert st_dj == "django"
    assert fname_dj == "test_generated_django_tds.py"
    assert "SESSION_COOKIE_HTTPONLY" in code_dj

    # 3. Spring Boot
    sp_dir = tmp_path / "sp"
    sp_dir.mkdir()
    (sp_dir / "pom.xml").write_text("<project><artifactId>spring-boot-starter-web</artifactId></project>", encoding="utf-8")
    (sp_dir / "OrderController.java").write_text(
        "@RestController\nclass OrderController {\n"
        '  @PreAuthorize("isAuthenticated()")\n'
        '  @GetMapping("/api/orders/{id}")\n'
        "  String getOrder() { return \"ok\"; }\n"
        "}\n",
        encoding="utf-8",
    )
    st_sp, fname_sp, code_sp = generate_multistack_tests(sp_dir)
    assert st_sp == "spring_boot"
    assert fname_sp == "GeneratedDefensiveTdsTest.java"
    assert "MockMvc" in code_sp
    assert "/api/orders/1" in code_sp

    # 4. FastAPI (sample app)
    st_fa, fname_fa, code_fa = generate_multistack_tests(ROOT / "app", stack="fastapi")
    assert st_fa == "fastapi"
    assert fname_fa == "test_generated_fastapi_tds.py"
    assert "test_generated_unauthenticated_access_blocked" in code_fa


def test_html_report_embeds_rlaif_and_dashboard_exports_sarif(tmp_path: Path):
    rlaif_data = collect_rlaif_artifacts(ROOT / "reports")
    assert rlaif_data is not None
    assert "pilot" in rlaif_data
    assert "onpolicy" in rlaif_data
    assert "eval" in rlaif_data

    sample_audit = {
        "target": "app",
        "sast_findings": [],
        "secret_findings": [],
        "dependency_findings": [],
        "bandit_findings": [],
        "fastapi_policy_audit": {
            "files_scanned": 5,
            "tier_counts": {"admin_only": 1, "owner_scoped": 1, "authenticated": 2, "public": 1},
            "security_headers_detected": ["x-content-type-options"],
            "policy_findings": [],
            "public_routes": [],
            "authenticated_routes": [],
            "admin_only_routes": [],
            "owner_scoped_routes": [],
        },
    }
    html_out = render_html_report(sample_audit, rlaif_summary=rlaif_data)
    assert "Defensive RLAIF + RLVR" in html_out
    assert "Cumulative RLAIF API Spend" in html_out
    assert "heldout_03_spring_xxe_idor" in html_out

    client = TestClient(dashboard_app, base_url="http://127.0.0.1")
    resp = client.get("/api/export/sarif")
    assert resp.status_code == 200
    assert "application/sarif+json" in resp.headers["content-type"]
    sarif_obj = json.loads(resp.text)
    assert sarif_obj["version"] == "2.1.0"


def test_unified_tds_cli_audit_gen_tests_report_and_rlaif_dry_run(tmp_path: Path):
    json_out = tmp_path / "audit.json"
    sarif_out = tmp_path / "audit.sarif.json"
    html_out = tmp_path / "report.html"
    gen_out = tmp_path / "gen_test.py"

    rc_audit = tds_main(
        [
            "audit",
            str(ROOT / "app"),
            "--stack",
            "fastapi",
            "--with-secrets",
            "--with-deps",
            "--json-out",
            str(json_out),
            "--sarif-out",
            str(sarif_out),
            "--html-out",
            str(html_out),
            "--include-rlaif",
        ]
    )
    assert rc_audit == 0
    assert json_out.exists()
    assert sarif_out.exists()
    assert html_out.exists()
    assert "Defensive RLAIF + RLVR" in html_out.read_text(encoding="utf-8")

    rc_gen = tds_main(["gen-tests", str(ROOT / "app"), "--stack", "fastapi", "--out", str(gen_out)])
    assert rc_gen == 0
    assert gen_out.exists()

    rc_rlaif = tds_main(
        [
            "rlaif",
            "train",
            "--",
            "--dataset",
            str(ROOT / "reports" / "rlaif" / "dpo_onpolicy_dataset.jsonl"),
            "--preset",
            "8gb",
            "--gold-only",
            "--dry-run",
        ]
    )
    assert rc_rlaif == 0
