"""End-to-end Defensive TDS pipeline runner (v2 — all 8 packages + Secrets + Deps + SARIF).

Stages:
  1. Static security guards (8-package AST SAST + optional Secret Guard, Dependency Guard, Bandit)
  2. Sandbox DB schema-only clone (0 production rows) + synthetic data seeding
  3. Defensive TDS pytest suite (auth, RBAC, DTO hygiene, headers, literal query safety)
  4. Optional vendor-agnostic LLM defensive code review (via `tds_models.yaml`)
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.db import init_schema
from reporting.sarif_export import export_sarif
from reviewer.tds_reviewer import resolve_active_profile, run_review
from sandbox.clone_schema import clone_schema_only
from sandbox.seed_synthetic import seed_sandbox_db
from security.dependency_guard import audit_dependencies
from security.secret_guard import scan_paths_for_secrets
from security.static_guard import scan_paths

FIRST_PARTY_PACKAGES = [
    "app",
    "sandbox",
    "security",
    "reviewer",
    "generator",
    "reporting",
    "rlaif",
    "cli",
]


def _print_header(title: str) -> None:
    print(f"\n{'=' * 64}\n{title}\n{'=' * 64}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Defensive TDS end-to-end CI gate pipeline.")
    parser.add_argument(
        "--skip-llm",
        action="store_true",
        help="Skip Stage 4 LLM review (recommended for fast deterministic CI).",
    )
    parser.add_argument(
        "--with-bandit",
        action="store_true",
        help="Also execute Bandit static analyzer against app/.",
    )
    parser.add_argument(
        "--with-secrets",
        action="store_true",
        help="Run deterministic Secret & Credential Leak Guard across all first-party packages.",
    )
    parser.add_argument(
        "--with-deps",
        action="store_true",
        help="Run deterministic Dependency & Supply-Chain Guard on repository manifests.",
    )
    parser.add_argument(
        "--sarif-out",
        type=Path,
        default=None,
        help="Optional output path for SARIF 2.1.0 security findings.",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        help="Optional tds_models.yaml profile name for Stage 4 LLM review.",
    )
    parser.add_argument(
        "--review-target",
        type=Path,
        default=Path("app/main.py"),
        help="File or directory passed to Stage 4 LLM defensive reviewer.",
    )
    args = parser.parse_args(argv)

    scan_dirs = [ROOT / pkg for pkg in FIRST_PARTY_PACKAGES if (ROOT / pkg).exists()]
    sarif_payload: dict[str, Any] = {
        "target": str(ROOT),
        "sast_findings": [],
        "secret_findings": [],
        "dependency_findings": [],
    }
    blocked = False

    # Stage 1: Static Security Guard (AST SAST across all 8 packages)
    _print_header("[Stage 1/4] Static Security Guards (8-Package AST SAST)")
    findings = scan_paths(scan_dirs)
    sarif_payload["sast_findings"] = [asdict(f) for f in findings]
    if findings:
        for item in findings:
            print(f"[{item.severity}] {item.rule_id} {item.file}:{item.line} - {item.message}")
        print("[FAIL] AST static guard detected insecure coding patterns.")
        blocked = True
    else:
        print(f"[PASS] 0 insecure coding patterns found across {len(scan_dirs)} packages.")

    if args.with_secrets:
        print("\n[Stage 1b] Running Secret & Credential Leak Guard ...")
        secret_findings = scan_paths_for_secrets(scan_dirs)
        sarif_payload["secret_findings"] = [asdict(s) for s in secret_findings]
        if any(s.severity == "HIGH" for s in secret_findings):
            for s in secret_findings:
                print(f"[{s.severity}] {s.rule_id} {s.file}:{s.line} ({s.masked_preview}) - {s.message}")
            print("[FAIL] Secret guard detected HIGH hardcoded credential risk.")
            blocked = True
        else:
            print(f"[PASS] Secret guard completed ({len(secret_findings)} findings, 0 HIGH).")

    if args.with_deps:
        print("\n[Stage 1c] Running Dependency & Supply-Chain Guard ...")
        dep_report = audit_dependencies(ROOT)
        sarif_payload["dependency_findings"] = [asdict(d) for d in dep_report.findings]
        high_deps = [d for d in dep_report.findings if d.severity == "HIGH"]
        if high_deps:
            for d in high_deps:
                print(f"[{d.severity}] {d.rule_id} {d.file}:{d.line} - {d.message}")
            print("[FAIL] Dependency guard detected HIGH vulnerable/insecure packages.")
            blocked = True
        else:
            print(
                f"[PASS] Dependency guard checked {len(dep_report.components)} components "
                f"({len(dep_report.findings)} advisory findings, 0 HIGH)."
            )

    if args.sarif_out:
        sarif_path = args.sarif_out if args.sarif_out.is_absolute() else (ROOT / args.sarif_out)
        sarif_doc = export_sarif(sarif_payload, sarif_path)
        print(f"[SARIF] Exported {len(sarif_doc['runs'][0]['results'])} findings -> {sarif_path}")

    if blocked:
        return 1

    if args.with_bandit:
        print("\n[Stage 1d] Running Bandit on app/ ...")
        bandit_res = subprocess.run(
            [sys.executable, "-m", "bandit", "-r", str(ROOT / "app"), "-q"],
            check=False,
        )
        if bandit_res.returncode != 0:
            print("[FAIL] Bandit reported security issues.")
            return bandit_res.returncode
        print("[PASS] Bandit reported 0 issues.")

    # Stage 2: Schema-only Sandbox Cloning + Synthetic Seeding
    _print_header("[Stage 2/4] Sandbox Schema-Only Clone & Synthetic Seeding")
    with tempfile.TemporaryDirectory(prefix="tds_sandbox_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        source_db = tmp_path / "source.db"
        sandbox_db = tmp_path / "sandbox.db"

        init_schema(source_db)
        clone_stats = clone_schema_only(source_db, sandbox_db)
        seed_stats = seed_sandbox_db(sandbox_db)
        print(
            f"[PASS] Schema cloned: {clone_stats['tables_cloned']} tables, "
            f"{clone_stats['rows_copied']} source rows copied."
        )
        print(
            f"[PASS] Synthetic seed applied: {seed_stats['synthetic_users']} users, "
            f"{seed_stats['synthetic_orders']} orders."
        )

        # Stage 3: Defensive TDS Test Suite
        _print_header("[Stage 3/4] Defensive TDS Security Invariant Tests (pytest)")
        env = os.environ.copy()
        env["TDS_DB_PATH"] = str(sandbox_db)
        pytest_res = subprocess.run(
            [sys.executable, "-m", "pytest", "-q"],
            cwd=str(ROOT),
            env=env,
            check=False,
        )
        if pytest_res.returncode != 0:
            print("[FAIL] Defensive TDS pytest suite failed.")
            return pytest_res.returncode
        print("[PASS] All defensive TDS security invariant tests passed.")

    # Stage 4: Vendor-Agnostic LLM Defensive Code Review
    _print_header("[Stage 4/4] Vendor-Agnostic LLM Defensive Code Review")
    if args.skip_llm:
        print("[SKIP] --skip-llm flag set. Deterministic checks completed successfully.")
        return 0

    profile = resolve_active_profile(args.profile)
    review_target = ROOT / args.review_target if not args.review_target.is_absolute() else args.review_target
    print(f"Invoking profile={profile.name} (model={profile.model}, target={review_target.name}) ...", flush=True)
    try:
        review_md = run_review(review_target, profile_name=profile.name)
        print("\n" + review_md)
    except Exception as exc:
        print(f"[WARN] LLM review unavailable ({exc}). Deterministic gates still PASSED.")
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
