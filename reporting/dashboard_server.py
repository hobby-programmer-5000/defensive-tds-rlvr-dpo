"""Live local Defensive TDS Dashboard Server (FastAPI + Uvicorn, loopback-only).

Run locally:
  python -m reporting.dashboard_server
Then open:
  http://127.0.0.1:8765
"""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reporting.html_report import collect_rlaif_artifacts, collect_saved_benchmarks, render_html_report
from reporting.sarif_export import build_sarif_document
from security.dependency_guard import audit_dependencies
from security.fastapi_auditor import audit_fastapi_repo
from security.multistack_auditor import (
    audit_polyglot_repository,
    audit_repository_multistack,
    detect_stack,
    detect_stacks,
)
from security.secret_guard import scan_paths_for_secrets
from security.static_guard import scan_paths

dashboard_app = FastAPI(title="Defensive TDS Live Dashboard", version="0.1.0")

# In-memory latest audit state for export (no hardcoded stale test counts)
_LATEST_STATE: dict[str, Any] = {
    "audit_json": None,
    "test_summary": None,
}

# Host names the dashboard answers to. main() adds the bind host when --host is given.
_ALLOWED_HOSTS: list[str] = ["127.0.0.1", "localhost"]


def _is_foreign_origin_write(method: str, origin: str | None, host: str | None) -> bool:
    """True for a non-GET request whose Origin header names another origin than the dashboard itself."""
    if method == "GET" or origin is None:
        return False
    try:
        origin_netloc = urlsplit(origin).netloc
    except ValueError:
        return True
    return origin_netloc.lower() != (host or "").lower()


@dashboard_app.middleware("http")
async def security_headers_middleware(request: Request, call_next) -> Response:
    if _is_foreign_origin_write(request.method, request.headers.get("origin"), request.headers.get("host")):
        # A page on another site must not be able to start audits or test runs (CSRF).
        response: Response = JSONResponse(status_code=403, content={"detail": "Cross-origin request refused."})
    else:
        response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Cache-Control"] = "no-store"
    return response


# Added last so it runs first: a request whose Host header is not a local name gets 400 (DNS rebinding).
# The middleware is built on the first request, so a host appended by main() before startup is included.
dashboard_app.add_middleware(TrustedHostMiddleware, allowed_hosts=_ALLOWED_HOSTS)


class AuditRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    repo_path: str = Field(min_length=1, max_length=260)
    stack: Literal[
        "auto",
        "polyglot",
        "fastapi",
        "flask",
        "django",
        "nextjs",
        "express_nestjs",
        "spring_boot",
        "go_web",
        "aspnet_core",
        "rails",
        "laravel",
        "rust_web",
        "infra_iac",
    ] = "auto"


def _resolve_safe_workspace_path(rel_path: str) -> Path:
    """Resolve user-supplied path strictly inside the project workspace (prevent path traversal)."""
    candidate = (ROOT / rel_path).resolve()
    root_resolved = ROOT.resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail="Path must stay within the defensive-tds-mvp workspace.",
        ) from exc
    if not candidate.exists():
        raise HTTPException(status_code=404, detail=f"Target path not found: {rel_path}")
    return candidate


def _run_audit_payload(target: Path, stack: str = "auto") -> dict[str, Any]:
    secrets = [asdict(f) for f in scan_paths_for_secrets([target])]
    dep_report = audit_dependencies(target)
    dep_findings = [asdict(f) for f in dep_report.findings]

    if stack == "polyglot":
        poly = audit_polyglot_repository(target, include_infra=True)
        poly["secret_findings"] = secrets
        poly["dependency_findings"] = dep_findings
        return poly

    if stack == "auto":
        detected = detect_stacks(target, include_infra=False)
        if len(detected) > 1:
            poly = audit_polyglot_repository(target, include_infra=True)
            poly["secret_findings"] = secrets
            poly["dependency_findings"] = dep_findings
            return poly
        chosen = detected[0]
    else:
        chosen = stack

    if chosen == "fastapi":
        sast = scan_paths([target])
        fa = audit_fastapi_repo(target)
        return {
            "target": str(target),
            "sast_findings": [
                {
                    **asdict(f),
                    "file": Path(f.file).relative_to(target).as_posix()
                    if str(f.file).startswith(str(target))
                    else f.file,
                }
                for f in sast
            ],
            "secret_findings": secrets,
            "dependency_findings": dep_findings,
            "bandit_findings": [],
            "fastapi_policy_audit": {
                "files_scanned": fa.files_scanned,
                "tier_counts": fa.tier_counts(),
                "security_headers_detected": fa.security_headers_detected,
                "sensitive_table_models": fa.sensitive_table_models,
                "policy_findings": [asdict(p) for p in fa.policy_findings],
                "public_routes": [asdict(r) for r in fa.routes if r.access_tier == "public"],
                "authenticated_routes": [asdict(r) for r in fa.routes if r.access_tier == "authenticated"],
                "admin_only_routes": [asdict(r) for r in fa.routes if r.access_tier == "admin_only"],
                "owner_scoped_routes": [asdict(r) for r in fa.routes if r.access_tier == "owner_scoped"],
                "protected_route_count": sum(1 for r in fa.routes if r.has_auth_guard),
            },
        }
    ms_payload = audit_repository_multistack(target, stack=chosen).to_dict()
    ms_payload["secret_findings"] = secrets
    ms_payload["dependency_findings"] = dep_findings
    return ms_payload


def _load_default_audit() -> dict[str, Any]:
    if _LATEST_STATE["audit_json"] is not None:
        return _LATEST_STATE["audit_json"]
    saved = ROOT / "reports" / "audit_fastapi_template_v2.json"
    if saved.exists():
        return json.loads(saved.read_text(encoding="utf-8"))
    return _run_audit_payload(ROOT / "app", stack="fastapi")


@dashboard_app.get("/", response_class=HTMLResponse)
def index(
    repo: str | None = Query(default=None, max_length=260),
    stack: str = Query(default="auto"),
) -> HTMLResponse:
    if repo:
        target = _resolve_safe_workspace_path(repo)
        audit_data = _run_audit_payload(target, stack=stack)
        _LATEST_STATE["audit_json"] = audit_data
    else:
        audit_data = _load_default_audit()

    benchmarks = collect_saved_benchmarks(audit_data, ROOT / "reports")
    rlaif_summary = collect_rlaif_artifacts(ROOT / "reports")
    html_doc = render_html_report(
        audit_data,
        benchmarks=benchmarks,
        rlaif_summary=rlaif_summary,
        test_summary=_LATEST_STATE["test_summary"],
        title="Defensive TDS Live Dashboard",
        live_dashboard=True,
    )
    return HTMLResponse(content=html_doc)


@dashboard_app.post("/api/audit")
def api_run_audit(req: AuditRequest) -> dict[str, Any]:
    target = _resolve_safe_workspace_path(req.repo_path)
    audit_data = _run_audit_payload(target, stack=req.stack)
    _LATEST_STATE["audit_json"] = audit_data
    return {"status": "ok", "audit": audit_data}


@dashboard_app.post("/api/run-tests")
def api_run_tests() -> dict[str, Any]:
    res = subprocess.run(
        [sys.executable, "-m", "pytest", "tests", "-q"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    summary = lines[-1] if lines else f"exit code {res.returncode}"
    import re

    m_pass = re.search(r"(\d+)\s+passed", summary)
    m_fail = re.search(r"(\d+)\s+failed", summary)
    if m_pass:
        passed_n = int(m_pass.group(1))
        failed_n = int(m_fail.group(1)) if m_fail else 0
        _LATEST_STATE["test_summary"] = {
            "passed": passed_n,
            "total": passed_n + failed_n,
            "note": summary,
        }
    return {
        "passed": res.returncode == 0,
        "returncode": res.returncode,
        "summary": summary,
    }


@dashboard_app.get("/api/export/html")
def api_export_html() -> Response:
    audit_data = _load_default_audit()
    benchmarks = collect_saved_benchmarks(audit_data, ROOT / "reports")
    rlaif_summary = collect_rlaif_artifacts(ROOT / "reports")
    html_doc = render_html_report(
        audit_data,
        benchmarks=benchmarks,
        rlaif_summary=rlaif_summary,
        test_summary=_LATEST_STATE["test_summary"],
        title="Defensive TDS Exported Security Report",
        live_dashboard=False,
    )
    return Response(
        content=html_doc,
        media_type="text/html; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="defensive_tds_report.html"'},
    )


@dashboard_app.get("/api/export/sarif")
def api_export_sarif() -> Response:
    audit_data = _load_default_audit()
    sarif_doc = build_sarif_document(audit_data)
    return Response(
        content=json.dumps(sarif_doc, indent=2, ensure_ascii=False),
        media_type="application/sarif+json; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="defensive_tds.sarif.json"'},
    )


def main(host: str = "127.0.0.1", port: int = 8765) -> None:
    if host not in _ALLOWED_HOSTS:
        _ALLOWED_HOSTS.append(host)
    uvicorn.run(dashboard_app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
