"""Generic external FastAPI repository Defensive TDS auditor & runner.

Runs a 4-stage defensive audit against any FastAPI backend directory:
  Stage 1: AST Static Security Guard (6 rules) + Bandit
  Stage 2: FastAPI Defensive Policy Audit (Route Auth Inventory, CORS/Headers, Token TTL, DTO hygiene)
  Stage 3: Optional isolated sandbox TDS integration tests
  Stage 4: Structured local LLM defensive review grounded in Stage 1-2 JSON facts
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reviewer.tds_reviewer import get_llm_config, review_audit_report
from security.fastapi_auditor import audit_fastapi_repo
from security.static_guard import scan_paths


def _header(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Defensive TDS audit against an external FastAPI repository.")
    parser.add_argument("--repo", type=Path, required=True, help="Path to target backend directory (e.g., .../backend/app)")
    parser.add_argument("--report-name", type=str, default="external_repo", help="Base filename under reports/")
    parser.add_argument("--with-bandit", action="store_true", help="Also run Bandit SAST")
    parser.add_argument("--skip-llm", action="store_true", help="Skip Stage 4 local LLM synthesis")
    parser.add_argument(
        "--fail-on-severity",
        choices=["NONE", "LOW", "MEDIUM", "HIGH"],
        default="NONE",
        help="Return exit code 1 if any SAST or FastAPI policy finding meets or exceeds this severity.",
    )
    args = parser.parse_args()

    target_path = args.repo if args.repo.is_absolute() else (ROOT / args.repo).resolve()
    if not target_path.exists():
        print(f"[ERROR] Target path not found: {target_path}", file=sys.stderr)
        return 2

    reports_dir = ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Stage 1: AST SAST + Bandit
    _header(f"[Stage 1/3] Static Security Guard (AST SAST) -> {target_path.name}")
    sast_findings = scan_paths([target_path])
    print(f"AST SAST findings: {len(sast_findings)}", flush=True)
    for item in sast_findings:
        rel = Path(item.file).relative_to(target_path).as_posix() if str(item.file).startswith(str(target_path)) else item.file
        print(f"  - [{item.severity}] {item.rule_id} {rel}:{item.line} - {item.message}", flush=True)

    bandit_summary: list[dict] = []
    if args.with_bandit:
        print("\n[Stage 1b] Running Bandit JSON scan ...", flush=True)
        bandit_res = subprocess.run(
            [sys.executable, "-m", "bandit", "-r", str(target_path), "-f", "json", "-q"],
            capture_output=True,
            text=True,
            check=False,
        )
        if bandit_res.stdout.strip():
            raw = json.loads(bandit_res.stdout)
            for res in raw.get("results", []):
                rel = Path(res["filename"]).relative_to(target_path).as_posix()
                bandit_summary.append(
                    {
                        "test_id": res["test_id"],
                        "severity": res["issue_severity"],
                        "confidence": res["issue_confidence"],
                        "file": rel,
                        "line": res["line_number"],
                        "text": res["issue_text"],
                    }
                )
        print(f"Bandit findings: {len(bandit_summary)}", flush=True)
        for b in bandit_summary:
            print(f"  - [{b['severity']}] {b['test_id']} {b['file']}:{b['line']} - {b['text']}", flush=True)

    # Stage 2: FastAPI Defensive Policy Audit
    _header("[Stage 2/3] FastAPI Defensive Policy & Route Auth Inventory Audit")
    fastapi_report = audit_fastapi_repo(target_path)
    md_report = fastapi_report.to_markdown()
    print(md_report, flush=True)

    combined_payload = {
        "target": str(target_path),
        "sast_findings": [
            {
                **asdict(f),
                "file": Path(f.file).relative_to(target_path).as_posix()
                if str(f.file).startswith(str(target_path))
                else f.file,
            }
            for f in sast_findings
        ],
        "bandit_findings": bandit_summary,
        "fastapi_policy_audit": {
            "files_scanned": fastapi_report.files_scanned,
            "tier_counts": fastapi_report.tier_counts(),
            "security_headers_detected": fastapi_report.security_headers_detected,
            "sensitive_table_models": fastapi_report.sensitive_table_models,
            "policy_findings": [asdict(p) for p in fastapi_report.policy_findings],
            "public_routes": [asdict(r) for r in fastapi_report.routes if r.access_tier == "public"],
            "authenticated_routes": [asdict(r) for r in fastapi_report.routes if r.access_tier == "authenticated"],
            "admin_only_routes": [asdict(r) for r in fastapi_report.routes if r.access_tier == "admin_only"],
            "owner_scoped_routes": [asdict(r) for r in fastapi_report.routes if r.access_tier == "owner_scoped"],
            "protected_route_count": sum(1 for r in fastapi_report.routes if r.has_auth_guard),
        },
    }

    json_out = reports_dir / f"audit_{args.report_name}.json"
    md_out = reports_dir / f"audit_{args.report_name}.md"
    json_out.write_text(json.dumps(combined_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    md_out.write_text(md_report, encoding="utf-8")
    print(f"\n[SAVED] JSON -> {json_out}\n[SAVED] MD   -> {md_out}", flush=True)

    # Stage 3: Local LLM Structured Defensive Synthesis
    _header("[Stage 3/3] Local LLM Fact-Grounded Defensive Synthesis")
    if args.skip_llm:
        print("[SKIP] --skip-llm enabled.", flush=True)
    else:
        cfg = get_llm_config()
        print(f"Connecting to {cfg['base_url']} (model={cfg['model']}) ...", flush=True)
        try:
            llm_md = review_audit_report(combined_payload)
            print("\n" + llm_md, flush=True)
            llm_out = reports_dir / f"llm_review_{args.report_name}.md"
            llm_out.write_text(llm_md, encoding="utf-8")
            print(f"\n[SAVED] LLM Review -> {llm_out}", flush=True)
        except Exception as exc:
            print(f"[WARN] Local LLM synthesis unavailable ({exc}).", flush=True)

    # CI Severity Gate evaluation
    if args.fail_on_severity != "NONE":
        rank = {"LOW": 1, "MEDIUM": 2, "HIGH": 3}
        threshold = rank[args.fail_on_severity]
        blocking = [
            f for f in [*sast_findings, *fastapi_report.policy_findings]
            if rank.get(f.severity.upper(), 0) >= threshold
        ]
        if blocking:
            print(
                f"\n[CI GATE FAIL] {len(blocking)} finding(s) reached severity >= {args.fail_on_severity}.",
                flush=True,
            )
            return 1
        print(f"\n[CI GATE PASS] 0 findings with severity >= {args.fail_on_severity}.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
