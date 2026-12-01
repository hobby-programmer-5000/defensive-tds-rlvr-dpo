"""Deterministic Secret & Credential Leak Guard (OWASP A02, $0 offline).

Scans source and config files for hardcoded private keys, cloud/API provider tokens,
credentialed database DSNs, and high-entropy secret assignments.

Security hygiene:
  - Never prints or stores raw secret values; always masks previews (`prefix****suffix`).
  - Ignores safe placeholders (`changethis`, `placeholder`, `example`, `dummy`, env lookups)
    and respects inline `# tds-secret: ignore` markers.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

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

SCAN_EXTENSIONS = {
    ".py",
    ".js",
    ".ts",
    ".tsx",
    ".jsx",
    ".java",
    ".kt",
    ".go",
    ".cs",
    ".rb",
    ".erb",
    ".php",
    ".rs",
    ".yml",
    ".yaml",
    ".json",
    ".toml",
    ".ini",
    ".cfg",
    ".properties",
    ".env",
    ".sh",
    ".ps1",
}

PLACEHOLDER_HINTS = (
    "changethis",
    "change-me",
    "changeme",
    "placeholder",
    "example",
    "dummy",
    "sample",
    "your-secret",
    "your_secret",
    "your-api-key",
    "your_api_key",
    "test-secret",
    "test_secret",
    "fake-secret",
    "mock",
    "dev-only",
    "not-a-secret",
    "replace-me",
    "xxxx",
    "00000000",
)

PRIVATE_KEY_RE = re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP |ENCRYPTED )?PRIVATE KEY-----")

PROVIDER_TOKEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("AWS Access Key ID", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("Google API Key", re.compile(r"\bAIza[0-9A-Za-z\-_]{35}\b")),
    ("GitHub Personal Access Token", re.compile(r"\b(?:ghp_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{22,82})\b")),
    ("Anthropic API Key", re.compile(r"\bsk-ant-[A-Za-z0-9\-_]{20,}\b")),
    ("OpenAI API Key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9\-_]{24,}\b")),
    ("Slack Token", re.compile(r"\bxox[baprs]-[0-9A-Za-z\-]{10,48}\b")),
    ("Stripe Live Secret Key", re.compile(r"\bsk_live_[0-9a-zA-Z]{24,}\b")),
)

CREDENTIALED_DSN_RE = re.compile(
    r"\b(?:postgres|postgresql|mysql|mariadb|mongodb(?:\+srv)?|redis|amqp)://([^/\s:@]+):([^/\s@]{6,})@([^\s'\"`]+)",
    re.IGNORECASE,
)

SECRET_ASSIGN_RE = re.compile(
    r"(?i)\b([A-Z0-9_]*(?:SECRET|API_KEY|ACCESS_TOKEN|PRIVATE_KEY|JWT_KEY|PASSWORD|PASSWD|CLIENT_SECRET)[A-Z0-9_]*)\s*(?:=|:)\s*['\"]([^'\"]{16,})['\"]"
)


@dataclass(frozen=True)
class SecretFinding:
    rule_id: str
    severity: str
    file: str
    line: int
    message: str
    masked_preview: str


def _mask_secret(raw: str) -> str:
    if len(raw) <= 8:
        return "****"
    return f"{raw[:4]}****{raw[-4:]}"


def _shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def _looks_like_placeholder(value: str, full_line: str = "") -> bool:
    lower_val = value.lower()
    lower_line = full_line.lower()
    if any(h in lower_val for h in PLACEHOLDER_HINTS):
        return True
    if "${" in value or "{{" in value or value.startswith("$"):
        return True
    if re.fullmatch(r"[\{\<][A-Za-z0-9_.\- ]+[\}\>]", value.strip()):
        return True
    if lower_val in {"password", "passwd", "secret", "changeme", "postgres", "root", "admin"}:
        return True
    if "os.getenv" in lower_line or "os.environ" in lower_line or "process.env" in lower_line:
        return True
    if len(set(value)) <= 3:
        return True
    return False


def scan_text_for_secrets(content: str, rel_file: str) -> list[SecretFinding]:
    """Scan a single text buffer for hardcoded credentials (never returns raw secret values)."""
    findings: list[SecretFinding] = []
    for lineno, line in enumerate(content.splitlines(), start=1):
        if "tds-secret: ignore" in line or "tds-guard: ignore" in line:
            continue

        if PRIVATE_KEY_RE.search(line):
            findings.append(
                SecretFinding(
                    rule_id="TDS-SECRET-001",
                    severity="HIGH",
                    file=rel_file,
                    line=lineno,
                    message="Hardcoded private key PEM header detected. Move key material to a secrets manager.",
                    masked_preview="-----BEGIN **** KEY-----",
                )
            )
            continue

        matched_provider = False
        for provider_name, pattern in PROVIDER_TOKEN_PATTERNS:
            m = pattern.search(line)
            if m and not _looks_like_placeholder(m.group(0), line):
                findings.append(
                    SecretFinding(
                        rule_id="TDS-SECRET-002",
                        severity="HIGH",
                        file=rel_file,
                        line=lineno,
                        message=f"Potential hardcoded {provider_name} detected. Inject credentials via environment variables.",
                        masked_preview=_mask_secret(m.group(0)),
                    )
                )
                matched_provider = True
                break
        if matched_provider:
            continue

        dsn_m = CREDENTIALED_DSN_RE.search(line)
        if dsn_m:
            password_part = dsn_m.group(2)
            if not _looks_like_placeholder(password_part, line):
                findings.append(
                    SecretFinding(
                        rule_id="TDS-SECRET-003",
                        severity="HIGH",
                        file=rel_file,
                        line=lineno,
                        message="Hardcoded password inside database/broker connection URI detected. Use env vars.",
                        masked_preview=f"***:{_mask_secret(password_part)}@...",
                    )
                )
                continue

        assign_m = SECRET_ASSIGN_RE.search(line)
        if assign_m:
            key_name, value = assign_m.group(1), assign_m.group(2)
            if not _looks_like_placeholder(value, line) and _shannon_entropy(value) >= 3.6:
                findings.append(
                    SecretFinding(
                        rule_id="TDS-SECRET-004",
                        severity="MEDIUM",
                        file=rel_file,
                        line=lineno,
                        message=f"High-entropy hardcoded credential assigned to '{key_name}'. Load from environment or vault.",
                        masked_preview=_mask_secret(value),
                    )
                )
    return findings


def _iter_target_files(paths: Iterable[Path], include_tests: bool = False) -> list[tuple[Path, str]]:
    import os

    test_dirs = {"tests", "tests_external", "__tests__"}
    collected: list[tuple[Path, str]] = []
    for base in paths:
        if not base.exists():
            continue
        if base.is_file():
            collected.append((base, base.name))
            continue
        for dirpath, dirnames, filenames in os.walk(str(base)):
            dirnames[:] = sorted(
                d
                for d in dirnames
                if d not in SKIP_DIRS
                and not d.startswith(".venv")
                and (include_tests or d not in test_dirs)
            )
            for fname in sorted(filenames):
                file_path = Path(dirpath) / fname
                low_name = fname.lower()
                if low_name.endswith((".sample", ".example", ".template")):
                    continue
                if file_path.suffix.lower() not in SCAN_EXTENSIONS and not low_name.startswith(".env"):
                    continue
                try:
                    if file_path.stat().st_size > 512_000:
                        continue
                except OSError:
                    continue
                collected.append((file_path, file_path.relative_to(base).as_posix()))
    return collected


def scan_paths_for_secrets(paths: Iterable[Path], *, include_tests: bool = False) -> list[SecretFinding]:
    """Scan one or more files/directories for hardcoded secrets."""
    findings: list[SecretFinding] = []
    for file_path, rel_name in _iter_target_files(paths, include_tests=include_tests):
        try:
            text = file_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        findings.extend(scan_text_for_secrets(text, rel_name))
    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Defensive TDS Secret & Credential Leak Guard.")
    parser.add_argument("paths", nargs="+", type=Path, help="Files or directories to scan.")
    parser.add_argument("--include-tests", action="store_true", help="Also scan test directories.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    args = parser.parse_args(argv)

    findings = scan_paths_for_secrets(args.paths, include_tests=args.include_tests)
    if args.as_json:
        print(json.dumps([asdict(f) for f in findings], indent=2, ensure_ascii=False))
    elif not findings:
        print("[secret_guard] PASS: 0 hardcoded secret patterns detected.")
    else:
        for f in findings:
            print(f"[{f.severity}] {f.rule_id} {f.file}:{f.line} ({f.masked_preview}) - {f.message}")
    return 1 if any(f.severity == "HIGH" for f in findings) else 0


if __name__ == "__main__":
    raise SystemExit(main())
