"""Declarative YAML Custom Rule Engine (`tds_rules.yaml`, $0 offline).

Allows any team to add defensive static audit rules for ANY language, framework,
GraphQL schema, or internal DSL without touching Python source code.
"""

from __future__ import annotations

import fnmatch
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RULES_PATH = ROOT / "tds_rules.yaml"

SKIP_DIRS = {
    ".git",
    ".venv",
    ".venv-external",
    ".venv-dpo",
    "__pycache__",
    ".pytest_cache",
    "node_modules",
    "dist",
    "build",
    "target",
    "models",
    "external_targets",
    "reports",
}


@dataclass(frozen=True)
class CustomRule:
    rule_id: str
    severity: str
    stack: str
    file_globs: tuple[str, ...]
    pattern: re.Pattern[str]
    message: str
    ignore_marker: str = "tds-rule: ignore"


@dataclass(frozen=True)
class CustomRuleFinding:
    stack: str
    rule_id: str
    severity: str
    file: str
    line: int
    message: str


def load_custom_rules(rules_path: Path | None = None) -> list[CustomRule]:
    """Load declarative regex defensive rules from YAML."""
    path = rules_path or DEFAULT_RULES_PATH
    if not path.exists():
        return []
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    rules: list[CustomRule] = []
    for entry in raw.get("rules") or []:
        if not entry.get("enabled", True):
            continue
        flags = re.IGNORECASE if entry.get("ignore_case", False) else 0
        rules.append(
            CustomRule(
                rule_id=str(entry["id"]),
                severity=str(entry.get("severity", "MEDIUM")).upper(),
                stack=str(entry.get("stack", "custom")),
                file_globs=tuple(str(g) for g in (entry.get("file_globs") or ["*"])),
                pattern=re.compile(str(entry["pattern"]), flags),
                message=str(entry.get("message", "Custom defensive rule violation.")),
                ignore_marker=str(entry.get("ignore_marker", "tds-rule: ignore")),
            )
        )
    return rules


def scan_with_custom_rules(
    target_root: Path,
    *,
    rules_path: Path | None = None,
    include_tests: bool = False,
) -> list[CustomRuleFinding]:
    """Run all enabled rules from `tds_rules.yaml` across `target_root`."""
    rules = load_custom_rules(rules_path)
    if not rules or not target_root.exists():
        return []

    import os

    test_dirs = {"tests", "tests_external", "__tests__"}
    root = target_root.resolve()
    findings: list[CustomRuleFinding] = []

    file_entries: list[tuple[Path, str]] = []
    if root.is_file():
        file_entries.append((root, root.name))
    else:
        for dirpath, dirnames, filenames in os.walk(str(root)):
            dirnames[:] = sorted(
                d
                for d in dirnames
                if d not in SKIP_DIRS
                and not d.startswith(".venv")
                and (include_tests or d not in test_dirs)
            )
            for fname in sorted(filenames):
                fp = Path(dirpath) / fname
                file_entries.append((fp, fp.relative_to(root).as_posix()))

    for fpath, rel in file_entries:
        try:
            if fpath.stat().st_size > 512_000:
                continue
        except OSError:
            continue

        matched_rules = [
            r for r in rules if any(fnmatch.fnmatch(fpath.name, g) or fnmatch.fnmatch(rel, g) for g in r.file_globs)
        ]
        if not matched_rules:
            continue

        try:
            lines = fpath.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            continue

        for lineno, line in enumerate(lines, start=1):
            for rule in matched_rules:
                if rule.ignore_marker in line or "tds-guard: ignore" in line:
                    continue
                if rule.pattern.search(line):
                    findings.append(
                        CustomRuleFinding(
                            stack=rule.stack,
                            rule_id=rule.rule_id,
                            severity=rule.severity,
                            file=rel,
                            line=lineno,
                            message=rule.message,
                        )
                    )
    return findings


def findings_to_dicts(findings: list[CustomRuleFinding]) -> list[dict[str, Any]]:
    return [asdict(f) for f in findings]
