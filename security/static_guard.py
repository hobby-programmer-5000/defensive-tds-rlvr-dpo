"""Lightweight Python AST static security guard (zero external dependencies)."""

from __future__ import annotations

import argparse
import ast
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

SQL_EXEC_METHODS = {"execute", "executemany", "executescript"}
WEAK_HASH_FUNCS = {"md5", "sha1"}
DANGEROUS_BUILTINS = {"eval", "exec"}
SUBPROCESS_FUNCS = {"run", "Popen", "call", "check_call", "check_output"}


@dataclass(frozen=True)
class Finding:
    rule_id: str
    severity: str
    file: str
    line: int
    message: str


def _is_dynamic_string_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.JoinedStr):
        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mod)):
        return True
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "format"
    ):
        return True
    return False


def _has_ignore_comment(lines: list[str], lineno: int) -> bool:
    if 1 <= lineno <= len(lines):
        return "tds-guard: ignore" in lines[lineno - 1]
    return False


def scan_source(source: str, filename: str = "<memory>") -> list[Finding]:
    """Scan Python source code using AST rules for common insecure coding patterns."""
    tree = ast.parse(source, filename=filename)
    lines = source.splitlines()
    findings: list[Finding] = []
    is_test_file = "tests" in Path(filename).parts or Path(filename).name.startswith("test_")

    for node in ast.walk(tree):
        if isinstance(node, ast.Assert) and not is_test_file:
            lineno = getattr(node, "lineno", 1)
            if not _has_ignore_comment(lines, lineno):
                findings.append(
                    Finding(
                        rule_id="TDS-SAST-006",
                        severity="LOW",
                        file=filename,
                        line=lineno,
                        message=(
                            "assert statement used in non-test code. "
                            "Python -O strips assertions; use explicit if/raise checks for security guards."
                        ),
                    )
                )
            continue

        if not isinstance(node, ast.Call):
            continue
        lineno = getattr(node, "lineno", 1)
        if _has_ignore_comment(lines, lineno):
            continue

        # Rule 1: Dynamic SQL string construction in execute*()
        if isinstance(node.func, ast.Attribute) and node.func.attr in SQL_EXEC_METHODS:
            if node.args and _is_dynamic_string_expr(node.args[0]):
                findings.append(
                    Finding(
                        rule_id="TDS-SAST-001",
                        severity="HIGH",
                        file=filename,
                        line=lineno,
                        message=(
                            f"Dynamic SQL string passed to .{node.func.attr}(). "
                            "Use parameterized queries with placeholders instead."
                        ),
                    )
                )

        # Rule 2: Weak hash algorithms (MD5 / SHA-1)
        if (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "hashlib"
            and node.func.attr in WEAK_HASH_FUNCS
        ):
            findings.append(
                Finding(
                    rule_id="TDS-SAST-002",
                    severity="HIGH",
                    file=filename,
                    line=lineno,
                    message=(
                        f"Weak hash algorithm hashlib.{node.func.attr}() detected. "
                        "Use SHA-256/SHA-3 or PBKDF2/Argon2 for passwords."
                    ),
                )
            )

        # Rule 3a: Dangerous builtins eval() / exec()
        if isinstance(node.func, ast.Name) and node.func.id in DANGEROUS_BUILTINS:
            findings.append(
                Finding(
                    rule_id="TDS-SAST-003",
                    severity="HIGH",
                    file=filename,
                    line=lineno,
                    message=f"Dangerous dynamic execution call {node.func.id}() detected.",
                )
            )

        # Rule 3b: Unsafe pickle deserialization
        if (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "pickle"
            and node.func.attr in {"load", "loads"}
        ):
            findings.append(
                Finding(
                    rule_id="TDS-SAST-003",
                    severity="HIGH",
                    file=filename,
                    line=lineno,
                    message="Unsafe pickle deserialization detected. Prefer JSON or Pydantic schemas.",
                )
            )

        # Rule 3c: subprocess with shell=True
        if (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "subprocess"
            and node.func.attr in SUBPROCESS_FUNCS
        ):
            for kw in node.keywords:
                if (
                    kw.arg == "shell"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True
                ):
                    findings.append(
                        Finding(
                            rule_id="TDS-SAST-003",
                            severity="HIGH",
                            file=filename,
                            line=lineno,
                            message="subprocess called with shell=True. Pass argument lists with shell=False.",
                        )
                    )

        # Rule 4: TLS certificate verification disabled (verify=False)
        for kw in node.keywords:
            if (
                kw.arg == "verify"
                and isinstance(kw.value, ast.Constant)
                and kw.value.value is False
            ):
                findings.append(
                    Finding(
                        rule_id="TDS-SAST-004",
                        severity="MEDIUM",
                        file=filename,
                        line=lineno,
                        message="TLS verification disabled (verify=False). Keep certificate verification enabled.",
                    )
                )

        # Rule 5: Jinja2 Template / Environment without explicit autoescape
        func_name = (
            node.func.id
            if isinstance(node.func, ast.Name)
            else node.func.attr
            if isinstance(node.func, ast.Attribute)
            else ""
        )
        if func_name in {"Template", "Environment"}:
            # Verify jinja2 is imported in this module to avoid false positives
            if "jinja2" in source:
                has_safe_autoescape = any(
                    kw.arg == "autoescape"
                    and not (isinstance(kw.value, ast.Constant) and kw.value.value is False)
                    for kw in node.keywords
                )
                if not has_safe_autoescape:
                    findings.append(
                        Finding(
                            rule_id="TDS-SAST-005",
                            severity="HIGH",
                            file=filename,
                            line=lineno,
                            message=(
                                f"Jinja2 {func_name}() called without explicit autoescape=True "
                                "or select_autoescape(). Enable autoescaping to prevent HTML/XSS injection."
                            ),
                        )
                    )

    return findings


def scan_paths(paths: list[Path]) -> list[Finding]:
    """Recursively scan Python files under the given paths."""
    findings: list[Finding] = []
    for path in paths:
        if path.is_file() and path.suffix == ".py":
            findings.extend(scan_source(path.read_text(encoding="utf-8"), str(path)))
        elif path.is_dir():
            for py_file in sorted(path.rglob("*.py")):
                if any(part in {".venv", "__pycache__", ".git"} for part in py_file.parts):
                    continue
                findings.extend(scan_source(py_file.read_text(encoding="utf-8"), str(py_file)))
    return findings


def main() -> int:
    parser = argparse.ArgumentParser(description="Run defensive AST static security guard.")
    parser.add_argument("paths", nargs="+", type=Path, help="Files or directories to scan")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")
    args = parser.parse_args()

    findings = scan_paths(args.paths)
    if args.as_json:
        print(json.dumps([asdict(f) for f in findings], indent=2, ensure_ascii=False))
    else:
        if not findings:
            print("[static_guard] PASS: 0 insecure coding patterns detected.")
        else:
            for item in findings:
                print(
                    f"[{item.severity}] {item.rule_id} {item.file}:{item.line} - {item.message}"
                )
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
