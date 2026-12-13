"""Unified Defensive TDS CLI (`tds`) — run every polyglot & runtime workflow from any directory.

Subcommands:
  - tds gate        : Full deterministic CI gate (8-pkg AST + Secrets + Deps + Bandit + Sandbox + Pytest + SARIF)
  - tds audit       : Polyglot 11-stack + Infra/IaC + Custom YAML rules + Secrets + 8-ecosystem Deps audit
  - tds gen-tests   : Deterministically generate native defensive test suites for all 11 stacks (+ --polyglot)
  - tds verify-http : Stack-agnostic HTTP/OpenAPI runtime defensive contract verifier (any language server)
  - tds report      : Render standalone HTML report (with benchmarks & RLAIF) + optional SARIF 2.1.0
  - tds dashboard   : Launch loopback-only interactive FastAPI dashboard (127.0.0.1:8765)
  - tds rlaif       : Build RLAIF+RLVR dataset, train QLoRA DPO adapter, or run unseen A/B evaluation
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from generator.multistack_test_generator import generate_multistack_tests, generate_polyglot_tests
from reporting.html_report import (
    collect_rlaif_artifacts,
    collect_saved_benchmarks,
    render_html_report,
)
from reporting.sarif_export import export_sarif
from security.custom_rules import findings_to_dicts, scan_with_custom_rules
from security.dependency_guard import audit_dependencies
from security.fastapi_auditor import audit_fastapi_repo
from security.multistack_auditor import (
    SUPPORTED_APP_STACKS,
    SUPPORTED_STACKS,
    audit_polyglot_repository,
    audit_repository_multistack,
    detect_stacks,
)
from security.secret_guard import scan_paths_for_secrets
from security.static_guard import scan_paths


def _cmd_audit(args: argparse.Namespace) -> int:
    target = args.target.resolve()
    if not target.exists():
        print(f"[tds audit] ERROR: Target path not found: {target}", file=sys.stderr)
        return 2

    include_infra = not args.no_infra
    use_polyglot = args.stack == "polyglot"
    detected_app = detect_stacks(target, include_infra=False) if args.stack == "auto" else [args.stack]
    if args.stack == "auto" and len(detected_app) > 1:
        use_polyglot = True

    if use_polyglot:
        payload: dict[str, Any] = audit_polyglot_repository(
            target,
            include_infra=include_infra,
            custom_rules_path=args.custom_rules,
        )
        chosen = payload["detected_stack"]
        high_count = sum(1 for f in payload["findings"] if str(f.get("severity", "")).upper() == "HIGH") + sum(
            1 for f in payload.get("custom_rule_findings", []) if str(f.get("severity", "")).upper() == "HIGH"
        )
        total_findings = len(payload["findings"]) + len(payload.get("custom_rule_findings", []))
    else:
        chosen = detected_app[0]
        if chosen == "fastapi":
            sast = scan_paths([target])
            fa = audit_fastapi_repo(target)
            payload = {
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
            high_count = sum(1 for f in sast if f.severity == "HIGH") + sum(
                1 for p in fa.policy_findings if p.severity == "HIGH"
            )
            total_findings = len(sast) + len(fa.policy_findings)
        else:
            ms = audit_repository_multistack(target, stack=chosen)
            payload = ms.to_dict()
            high_count = sum(1 for f in ms.findings if f.severity == "HIGH")
            total_findings = len(ms.findings)

        if args.custom_rules is not None:
            custom = findings_to_dicts(scan_with_custom_rules(target, rules_path=args.custom_rules))
            payload["custom_rule_findings"] = custom
            high_count += sum(1 for c in custom if str(c.get("severity", "")).upper() == "HIGH")
            total_findings += len(custom)

    if args.with_secrets:
        secrets = scan_paths_for_secrets([target])
        payload["secret_findings"] = [asdict(s) for s in secrets]
        high_count += sum(1 for s in secrets if s.severity == "HIGH")
        total_findings += len(secrets)

    if args.with_deps:
        dep_rep = audit_dependencies(target)
        payload["dependency_findings"] = [asdict(d) for d in dep_rep.findings]
        payload["sbom_components"] = [asdict(c) for c in dep_rep.components]
        high_count += sum(1 for d in dep_rep.findings if d.severity == "HIGH")
        total_findings += len(dep_rep.findings)

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[tds audit] Wrote JSON -> {args.json_out}")

    if args.sarif_out:
        sarif_doc = export_sarif(payload, args.sarif_out)
        print(f"[tds audit] Wrote SARIF 2.1.0 ({len(sarif_doc['runs'][0]['results'])} results) -> {args.sarif_out}")

    if args.html_out:
        html_doc = render_html_report(
            payload,
            benchmarks=collect_saved_benchmarks(payload, ROOT / "reports") if args.include_benchmarks else None,
            rlaif_summary=collect_rlaif_artifacts(ROOT / "reports") if args.include_rlaif else None,
        )
        args.html_out.parent.mkdir(parents=True, exist_ok=True)
        args.html_out.write_text(html_doc, encoding="utf-8")
        print(f"[tds audit] Wrote HTML report -> {args.html_out}")

    print(
        f"[tds audit] target={target.name} stack={chosen} findings={total_findings} high={high_count}"
    )
    if args.fail_on_high and high_count > 0:
        return 1
    return 0


def _cmd_gen_tests(args: argparse.Namespace) -> int:
    if args.polyglot:
        out_dir = args.out or Path("generated_tds_tests")
        results = generate_polyglot_tests(args.target.resolve(), out_dir)
        for st, written in results:
            print(f"[tds gen-tests] stack={st} -> {written}")
        return 0

    stack_used, out_name, code = generate_multistack_tests(
        args.target.resolve(),
        stack=args.stack,
        out_path=args.out,
    )
    if args.out is None:
        print(code)
    else:
        print(f"[tds gen-tests] stack={stack_used} -> {out_name} ({len(code.splitlines())} lines)")
    return 0


def _cmd_verify_http(args: argparse.Namespace) -> int:
    from sandbox.runtime_http_verifier import main as verify_main

    extra = list(args.extra)
    if extra and extra[0] == "--":
        extra = extra[1:]
    return verify_main(extra)


def _cmd_report(args: argparse.Namespace) -> int:
    audit_path = args.audit_json if args.audit_json.is_absolute() else (ROOT / args.audit_json)
    audit_data = json.loads(audit_path.read_text(encoding="utf-8"))

    benchmarks = collect_saved_benchmarks(audit_data, ROOT / "reports") if args.include_benchmarks else None
    rlaif_summary = collect_rlaif_artifacts(ROOT / "reports") if args.include_rlaif else None
    test_summary = (
        {
            "passed": args.passed_tests,
            "total": args.total_tests if args.total_tests is not None else args.passed_tests,
            "note": args.test_note,
        }
        if args.passed_tests is not None
        else None
    )

    html_doc = render_html_report(
        audit_data,
        benchmarks=benchmarks,
        rlaif_summary=rlaif_summary,
        test_summary=test_summary,
    )
    out_path = args.out if args.out.is_absolute() else (ROOT / args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_doc, encoding="utf-8")
    print(f"[tds report] Wrote HTML -> {out_path} ({len(html_doc):,} bytes)")

    if args.sarif_out:
        sarif_path = args.sarif_out if args.sarif_out.is_absolute() else (ROOT / args.sarif_out)
        sarif_doc = export_sarif(audit_data, sarif_path)
        print(f"[tds report] Wrote SARIF 2.1.0 ({len(sarif_doc['runs'][0]['results'])} results) -> {sarif_path}")
    return 0


def _cmd_dashboard(args: argparse.Namespace) -> int:
    from reporting.dashboard_server import main as run_dashboard

    run_dashboard(host=args.host, port=args.port)
    return 0


def _cmd_gate(args: argparse.Namespace) -> int:
    from scripts.run_tds_pipeline import main as run_pipeline

    forwarded: list[str] = []
    if args.skip_llm:
        forwarded.append("--skip-llm")
    if args.with_bandit:
        forwarded.append("--with-bandit")
    if args.with_secrets:
        forwarded.append("--with-secrets")
    if args.with_deps:
        forwarded.append("--with-deps")
    if args.sarif_out:
        forwarded.extend(["--sarif-out", str(args.sarif_out)])
    if args.profile:
        forwarded.extend(["--profile", args.profile])
    return run_pipeline(forwarded)


def _cmd_rlaif(args: argparse.Namespace) -> int:
    action = args.rlaif_action
    extra = list(args.extra)
    if extra and extra[0] == "--":
        extra = extra[1:]

    if action == "build":
        from rlaif.build_dataset import main as build_main

        return build_main(extra)
    if action == "train":
        from rlaif.train_dpo import main as train_main

        return train_main(extra)
    if action == "eval":
        from rlaif.eval_dpo_adapter import main as eval_main

        return eval_main(extra)
    print(f"[tds rlaif] Unknown action: {action}", file=sys.stderr)
    return 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tds",
        description="Defensive TDS (Test-Driven Security) Unified Polyglot CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # tds gate
    p_gate = sub.add_parser("gate", help="Run full deterministic Defensive TDS CI gate.")
    p_gate.add_argument("--skip-llm", action="store_true", help="Skip LLM review stage.")
    p_gate.add_argument("--with-bandit", action="store_true", help="Run Bandit SAST.")
    p_gate.add_argument("--with-secrets", action="store_true", help="Run Secret & Credential Guard.")
    p_gate.add_argument("--with-deps", action="store_true", help="Run Dependency & Supply-Chain Guard.")
    p_gate.add_argument("--sarif-out", type=Path, default=None, help="Write SARIF 2.1.0 output.")
    p_gate.add_argument("--profile", type=str, default=None, help="tds_models.yaml profile name.")
    p_gate.set_defaults(func=_cmd_gate)

    # tds audit
    p_audit = sub.add_parser("audit", help="Audit any backend/polyglot repo (11 stacks + Infra/IaC + YAML rules).")
    p_audit.add_argument("target", type=Path, help="Target repository directory.")
    p_audit.add_argument(
        "--stack",
        choices=("auto", "polyglot") + SUPPORTED_STACKS,
        default="auto",
    )
    p_audit.add_argument("--no-infra", action="store_true", help="Skip Dockerfile/Compose/K8s/Terraform audit.")
    p_audit.add_argument("--custom-rules", type=Path, default=None, help="Custom YAML rules file (default: tds_rules.yaml in polyglot).")
    p_audit.add_argument("--with-secrets", action="store_true", help="Include Secret Guard scan.")
    p_audit.add_argument("--with-deps", action="store_true", help="Include 8-ecosystem Dependency & SBOM scan.")
    p_audit.add_argument("--json-out", type=Path, default=None)
    p_audit.add_argument("--sarif-out", type=Path, default=None)
    p_audit.add_argument("--html-out", type=Path, default=None)
    p_audit.add_argument("--include-benchmarks", action="store_true")
    p_audit.add_argument("--include-rlaif", action="store_true")
    p_audit.add_argument("--fail-on-high", action="store_true", help="Exit 1 if any HIGH finding exists.")
    p_audit.set_defaults(func=_cmd_audit)

    # tds gen-tests
    p_gen = sub.add_parser("gen-tests", help="Generate defensive test suites for all 11 backend stacks.")
    p_gen.add_argument("target", type=Path, help="Target repository directory.")
    p_gen.add_argument(
        "--stack",
        choices=("auto",) + SUPPORTED_APP_STACKS,
        default="auto",
    )
    p_gen.add_argument("--polyglot", action="store_true", help="Generate tests for ALL detected stacks in --out dir.")
    p_gen.add_argument("--out", type=Path, default=None, help="Output file or directory.")
    p_gen.set_defaults(func=_cmd_gen_tests)

    # tds verify-http
    p_http = sub.add_parser("verify-http", help="Run stack-agnostic HTTP/OpenAPI defensive contract checks.")
    p_http.add_argument("extra", nargs=argparse.REMAINDER, help="Flags forwarded to runtime_http_verifier.")
    p_http.set_defaults(func=_cmd_verify_http)

    # tds report
    p_rep = sub.add_parser("report", help="Render standalone HTML report and optional SARIF 2.1.0.")
    p_rep.add_argument("--audit-json", type=Path, required=True)
    p_rep.add_argument("--out", type=Path, default=Path("reports/defensive_tds_report.html"))
    p_rep.add_argument("--sarif-out", type=Path, default=None)
    p_rep.add_argument("--include-benchmarks", action="store_true")
    p_rep.add_argument("--include-rlaif", action="store_true")
    p_rep.add_argument("--passed-tests", type=int, default=None)
    p_rep.add_argument("--total-tests", type=int, default=None)
    p_rep.add_argument("--test-note", type=str, default="Local + PostgreSQL 16 Template Suites")
    p_rep.set_defaults(func=_cmd_report)

    # tds dashboard
    p_dash = sub.add_parser("dashboard", help="Launch live loopback-only Defensive TDS dashboard.")
    p_dash.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind address. Requests are answered only when their Host header is 127.0.0.1, localhost or this value.",
    )
    p_dash.add_argument("--port", type=int, default=8765)
    p_dash.set_defaults(func=_cmd_dashboard)

    # tds rlaif
    p_rlaif = sub.add_parser("rlaif", help="Run Defensive RLAIF+RLVR dataset build, DPO train, or eval.")
    p_rlaif.add_argument("rlaif_action", choices=("build", "train", "eval"))
    p_rlaif.add_argument("extra", nargs=argparse.REMAINDER, help="Flags forwarded to the selected RLAIF module.")
    p_rlaif.set_defaults(func=_cmd_rlaif)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
