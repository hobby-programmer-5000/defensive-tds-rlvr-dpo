"""OASIS SARIF 2.1.0 Exporter for Defensive TDS audits.

Converts any Defensive TDS audit payload (FastAPI v2 audit JSON, multi-stack audit JSON,
AST-SAST, Secret Guard, Dependency Guard, and Bandit findings) into strict SARIF 2.1.0
consumable by GitHub Code Scanning (`github/codeql-action/upload-sarif@v3`) and VS Code.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SARIF_SCHEMA = "https://json.schemastore.org/sarif-2.1.0.json"
SEVERITY_TO_SARIF_LEVEL = {
    "CRITICAL": "error",
    "HIGH": "error",
    "MEDIUM": "warning",
    "LOW": "note",
    "INFO": "note",
}
SEVERITY_TO_SECURITY_SCORE = {
    "CRITICAL": "9.5",
    "HIGH": "8.0",
    "MEDIUM": "5.5",
    "LOW": "2.5",
    "INFO": "1.0",
}


def _sanitize_artifact_uri(raw_file: str) -> str:
    """Convert any local path into a clean relative POSIX URI without exposing machine paths."""
    cleaned = str(raw_file or "unknown").replace("\\", "/")
    # Strip trailing :line if already embedded
    cleaned = re.sub(r":\d+$", "", cleaned)
    if re.match(r"^[A-Za-z]:/", cleaned) or cleaned.startswith("/"):
        try:
            rel = Path(raw_file.split(":")[0] if not re.match(r"^[A-Za-z]:", raw_file) else raw_file).resolve().relative_to(ROOT.resolve())
            return rel.as_posix()
        except (ValueError, OSError):
            parts = [p for p in cleaned.split("/") if p and not p.endswith(":")]
            return "/".join(parts[-2:]) if parts else "unknown"
    return cleaned.lstrip("./") or "unknown"


def _extract_file_and_line(item: dict[str, Any]) -> tuple[str, int]:
    raw_file = str(item.get("file") or item.get("filename") or "unknown")
    line = item.get("line") or item.get("line_number")
    if line is None:
        m = re.search(r":(\d+)$", raw_file)
        line = int(m.group(1)) if m else 1
    try:
        line_int = max(1, int(line))
    except (TypeError, ValueError):
        line_int = 1
    return _sanitize_artifact_uri(raw_file), line_int


def _collect_normalized_findings(audit_data: dict[str, Any]) -> list[dict[str, Any]]:
    collected: list[dict[str, Any]] = []

    def _add(entries: list[dict[str, Any]] | None, default_engine: str) -> None:
        for item in entries or []:
            uri, line = _extract_file_and_line(item)
            rule_id = str(item.get("rule_id") or item.get("test_id") or "TDS-RULE")
            sev = str(item.get("severity") or item.get("issue_severity") or "MEDIUM").upper()
            msg = str(item.get("message") or item.get("issue_text") or "Defensive security finding.")
            collected.append(
                {
                    "engine": str(item.get("source") or default_engine),
                    "rule_id": rule_id,
                    "severity": sev,
                    "uri": uri,
                    "line": line,
                    "message": msg,
                }
            )

    _add(audit_data.get("sast_findings"), "AST-SAST")
    _add(audit_data.get("secret_findings"), "SECRET-GUARD")
    _add(audit_data.get("dependency_findings"), "DEPENDENCY-GUARD")
    _add(audit_data.get("custom_rule_findings"), "CUSTOM-YAML")
    _add(audit_data.get("runtime_http_findings"), "RUNTIME-HTTP")
    _add(audit_data.get("bandit_findings"), "BANDIT")
    if not audit_data.get("runtime_http_findings"):
        _add(audit_data.get("findings"), "MULTISTACK-TDS")

    fp = audit_data.get("fastapi_policy_audit")
    if isinstance(fp, dict):
        _add(fp.get("policy_findings"), "FASTAPI-POLICY")

    return collected


def build_sarif_document(
    audit_data: dict[str, Any],
    *,
    tool_name: str = "Defensive-TDS",
    tool_version: str = "0.2.0",
) -> dict[str, Any]:
    """Build a valid SARIF 2.1.0 dictionary from any Defensive TDS audit JSON payload."""
    normalized = _collect_normalized_findings(audit_data)

    rules_by_id: dict[str, dict[str, Any]] = {}
    results: list[dict[str, Any]] = []

    for item in normalized:
        rule_id = item["rule_id"]
        sev = item["severity"]
        level = SEVERITY_TO_SARIF_LEVEL.get(sev, "warning")

        if rule_id not in rules_by_id:
            rules_by_id[rule_id] = {
                "id": rule_id,
                "shortDescription": {"text": f"{item['engine']} defensive rule {rule_id}"},
                "defaultConfiguration": {"level": level},
                "properties": {
                    "tags": ["security", "defensive-tds", item["engine"].lower()],
                    "security-severity": SEVERITY_TO_SECURITY_SCORE.get(sev, "5.0"),
                },
            }

        results.append(
            {
                "ruleId": rule_id,
                "level": level,
                "message": {"text": item["message"]},
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": item["uri"]},
                            "region": {"startLine": item["line"]},
                        }
                    }
                ],
                "properties": {
                    "engine": item["engine"],
                    "severity": sev,
                },
            }
        )

    return {
        "$schema": SARIF_SCHEMA,
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": tool_name,
                        "version": tool_version,
                        "informationUri": "https://owasp.org/www-project-application-security-verification-standard/",
                        "rules": list(rules_by_id.values()),
                    }
                },
                "results": results,
            }
        ],
    }


def export_sarif(audit_data: dict[str, Any], out_path: Path) -> dict[str, Any]:
    """Generate and persist a SARIF 2.1.0 file to `out_path`."""
    doc = build_sarif_document(audit_data)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    return doc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export Defensive TDS audit JSON to SARIF 2.1.0.")
    parser.add_argument("--audit-json", type=Path, required=True, help="Input audit JSON path.")
    parser.add_argument("--out", type=Path, default=Path("reports/defensive_tds.sarif.json"), help="Output SARIF path.")
    args = parser.parse_args(argv)

    audit_path = args.audit_json if args.audit_json.is_absolute() else (ROOT / args.audit_json)
    out_path = args.out if args.out.is_absolute() else (ROOT / args.out)
    audit_data = json.loads(audit_path.read_text(encoding="utf-8"))
    sarif = export_sarif(audit_data, out_path)
    n_results = len(sarif["runs"][0]["results"])
    print(f"[sarif_export] Wrote SARIF 2.1.0 ({n_results} results) -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
