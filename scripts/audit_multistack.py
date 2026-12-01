"""Unified Multi-Stack Defensive TDS CLI (FastAPI, Django/DRF, Express/NestJS, Spring Boot)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from security.multistack_auditor import audit_repository_multistack


def main() -> int:
    parser = argparse.ArgumentParser(description="Run multi-stack Defensive TDS audit.")
    parser.add_argument("--repo", type=Path, required=True, help="Target repository directory")
    parser.add_argument(
        "--stack",
        choices=["auto", "fastapi", "django", "express_nestjs", "spring_boot"],
        default="auto",
        help="Backend stack (auto-detected by default)",
    )
    parser.add_argument("--json-out", type=Path, help="Optional JSON output path")
    parser.add_argument(
        "--fail-on-severity",
        choices=["NONE", "LOW", "MEDIUM", "HIGH"],
        default="NONE",
    )
    args = parser.parse_args()

    target = args.repo if args.repo.is_absolute() else (ROOT / args.repo).resolve()
    report = audit_repository_multistack(target, stack=args.stack)
    print(report.to_markdown())

    if args.json_out:
        out_p = args.json_out if args.json_out.is_absolute() else (ROOT / args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    if args.fail_on_severity != "NONE":
        rank = {"LOW": 1, "MEDIUM": 2, "HIGH": 3}
        threshold = rank[args.fail_on_severity]
        blocking = [f for f in report.findings if rank.get(f.severity.upper(), 0) >= threshold]
        if blocking:
            print(f"\n[CI GATE FAIL] {len(blocking)} finding(s) >= {args.fail_on_severity}.")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
