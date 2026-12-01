"""Generic FastAPI Defensive Policy Auditor v2 (AST-based, zero target runtime dependency).

Inspects any FastAPI repository statically and extracts:
  1. 4-tier HTTP Route Access Inventory (`public`, `authenticated`, `owner_scoped`, `admin_only`)
  2. Missing owner/admin check detection on path-ID resource routes (`TDS-FASTAPI-005`)
  3. CORS & HTTP Security Header policy compliance (`TDS-FASTAPI-001`, `TDS-FASTAPI-002`)
  4. Token expiration hygiene (`TDS-FASTAPI-003`)
  5. ORM table vs API response_model sensitive-field separation (`TDS-FASTAPI-004`)
  6. Privileged field leakage in user-facing input schemas (`TDS-FASTAPI-006`)
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

HTTP_METHODS = {"get", "post", "put", "patch", "delete", "options", "head"}
PATH_PARAM_RE = re.compile(r"\{([^{}]+)\}")

AUTH_HINT_KEYWORDS = (
    "currentuser",
    "current_user",
    "superuser",
    "admin",
    "auth",
    "token",
    "oauth",
    "security",
    "permission",
    "require_",
)
ADMIN_HINT_KEYWORDS = (
    "superuser",
    "require_admin",
    "is_admin",
    "admin_only",
    "get_current_active_superuser",
    "role != 'admin'",
    'role != "admin"',
)
OWNERSHIP_HINTS = (
    "owner_id",
    "user_id == current_user",
    "current_user.user_id",
    "current_user.id",
    "== current_user",
    "!= current_user",
)
SENSITIVE_MODEL_FIELDS = {
    "password",
    "hashed_password",
    "password_hash",
    "password_salt",
    "secret",
    "secret_key",
    "api_secret",
}
PRIVILEGED_INPUT_FIELDS = {
    "is_superuser",
    "is_admin",
    "role",
    "roles",
    "permissions",
    "owner_id",
}
USER_SELF_SCHEMA_HINTS = ("register", "signup", "updateme", "createorder", "ordercreate", "itemcreate", "itemupdate")
SECURITY_HEADER_MARKERS = (
    "x-content-type-options",
    "x-frame-options",
    "content-security-policy",
    "strict-transport-security",
)


@dataclass
class RouteEntry:
    file: str
    line: int
    method: str
    path: str
    handler: str
    has_auth_guard: bool
    access_tier: str  # public | authenticated | owner_scoped | admin_only
    auth_signals: list[str]
    path_params: list[str]
    response_model: str | None


@dataclass
class PolicyFinding:
    rule_id: str
    severity: str
    file: str
    line: int
    message: str


@dataclass
class FastAPIAuditReport:
    target_root: str
    files_scanned: int
    routes: list[RouteEntry] = field(default_factory=list)
    policy_findings: list[PolicyFinding] = field(default_factory=list)
    security_headers_detected: list[str] = field(default_factory=list)
    sensitive_table_models: dict[str, list[str]] = field(default_factory=dict)

    def tier_counts(self) -> dict[str, int]:
        counts = {"public": 0, "authenticated": 0, "owner_scoped": 0, "admin_only": 0}
        for r in self.routes:
            counts[r.access_tier] = counts.get(r.access_tier, 0) + 1
        return counts

    def to_markdown(self) -> str:
        counts = self.tier_counts()
        lines = [
            f"# Defensive FastAPI Audit Report v2 (`{Path(self.target_root).name}`)",
            "",
            f"- **Files scanned:** {self.files_scanned}",
            (
                f"- **Routes discovered:** {len(self.routes)} "
                f"(Admin-only: {counts['admin_only']}, Owner-scoped: {counts['owner_scoped']}, "
                f"Authenticated: {counts['authenticated']}, Public: {counts['public']})"
            ),
            f"- **Security headers detected in code:** {', '.join(self.security_headers_detected) if self.security_headers_detected else 'None'}",
            f"- **Policy findings:** {len(self.policy_findings)}",
            "",
            "## 1. Policy Findings",
        ]
        if not self.policy_findings:
            lines.append("- No policy gaps detected.")
        else:
            for item in self.policy_findings:
                lines.append(
                    f"- **[{item.severity}] `{item.rule_id}`** (`{item.file}:{item.line}`): {item.message}"
                )

        lines.extend(
            [
                "",
                "## 2. Route Access-Tier Inventory",
                "| Tier | Method | Path | Handler | Auth Signals | Response Model |",
                "| :--- | :--- | :--- | :--- | :--- | :--- |",
            ]
        )
        tier_order = {"admin_only": 0, "owner_scoped": 1, "authenticated": 2, "public": 3}
        for route in sorted(self.routes, key=lambda r: (tier_order.get(r.access_tier, 9), r.path, r.method)):
            signals = ", ".join(route.auth_signals) if route.auth_signals else "-"
            lines.append(
                f"| `{route.access_tier}` | `{route.method}` | `{route.path}` | `{route.handler}` | `{signals}` | `{route.response_model or '-'}` |"
            )
        return "\n".join(lines)


def _const_str(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _eval_simple_int(node: ast.AST) -> int | None:
    """Safely evaluate integer arithmetic literals such as `60 * 24 * 8`."""
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Add, ast.Sub)):
        left = _eval_simple_int(node.left)
        right = _eval_simple_int(node.right)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Add):
            return left + right
        return left - right
    return None


def _extract_auth_signals(func_node: ast.FunctionDef | ast.AsyncFunctionDef, decorator: ast.Call) -> list[str]:
    signals: list[str] = []

    for kw in decorator.keywords:
        if kw.arg == "dependencies":
            dep_text = ast.unparse(kw.value)
            if any(hint in dep_text.lower() for hint in AUTH_HINT_KEYWORDS):
                signals.append(f"decorator:{dep_text}")

    all_args = list(func_node.args.args) + list(func_node.args.kwonlyargs)
    defaults = [None] * (len(func_node.args.args) - len(func_node.args.defaults)) + list(
        func_node.args.defaults
    )
    defaults += list(func_node.args.kw_defaults)

    for arg, default in zip(all_args, defaults):
        ann_text = ast.unparse(arg.annotation) if arg.annotation else ""
        def_text = ast.unparse(default) if default else ""
        combined = f"{arg.arg} {ann_text} {def_text}".lower()
        if any(hint in combined for hint in AUTH_HINT_KEYWORDS):
            if ann_text and def_text:
                label = f"{ann_text}={def_text}"
            else:
                label = ann_text or def_text or arg.arg
            entry = f"param:{label}"
            if entry not in signals:
                signals.append(entry)

    return signals


def _classify_access_tier(
    func_node: ast.FunctionDef | ast.AsyncFunctionDef,
    auth_signals: list[str],
    path_params: list[str],
) -> tuple[str, bool, bool]:
    """Classify route into (access_tier, has_admin_guard, has_owner_check)."""
    if not auth_signals:
        return "public", False, False

    signals_lower = " ".join(auth_signals).lower()
    body_source = ast.unparse(func_node).lower()

    has_decorator_or_dep_admin = any(hint in signals_lower for hint in ADMIN_HINT_KEYWORDS)
    # Match positive admin-only enforcement (e.g., `if not current_user.is_superuser`),
    # avoiding false matches on inverse guards like `if current_user.is_superuser: raise 403`.
    has_inline_admin = any(
        token in body_source
        for token in (
            "not current_user.is_superuser",
            "role != 'admin'",
            'role != "admin"',
        )
    )
    has_owner_check = any(hint in body_source for hint in OWNERSHIP_HINTS)

    # Admin-only via explicit dependency (e.g., require_admin, get_current_active_superuser)
    if has_decorator_or_dep_admin:
        return "admin_only", True, has_owner_check

    # Path-ID resource route checked against owner (with optional admin override)
    if path_params and has_owner_check:
        return "owner_scoped", has_inline_admin, True

    # Inline admin-only guard without ownership branch
    if has_inline_admin and not has_owner_check:
        return "admin_only", True, False

    return "authenticated", False, has_owner_check


def _extract_router_prefix(tree: ast.Module) -> str:
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            fn_name = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else ""
            if fn_name == "APIRouter":
                for kw in node.keywords:
                    if kw.arg == "prefix":
                        val = _const_str(kw.value)
                        if val:
                            return val
    return ""


def audit_source_map(source_map: dict[str, str], target_name: str = "<memory>") -> FastAPIAuditReport:
    """Audit an in-memory map of {rel_path: python_source} (great for unit & mutation tests)."""
    report = FastAPIAuditReport(target_root=target_name, files_scanned=len(source_map))
    detected_headers: set[str] = set()
    app_entry_file: str = target_name

    for rel_path, source in sorted(source_map.items()):
        source_lower = source.lower()
        tree = ast.parse(source, filename=rel_path)
        router_prefix = _extract_router_prefix(tree)

        for hdr in SECURITY_HEADER_MARKERS:
            if hdr in source_lower:
                detected_headers.add(hdr)

        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                fn_name = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else ""
                if fn_name == "FastAPI":
                    app_entry_file = rel_path

                # TDS-FASTAPI-001: CORSMiddleware policy
                if fn_name == "add_middleware" and node.args:
                    mw_name = ast.unparse(node.args[0])
                    if "CORSMiddleware" in mw_name:
                        kw_map = {kw.arg: ast.unparse(kw.value) for kw in node.keywords if kw.arg}
                        if kw_map.get("allow_credentials") == "True":
                            if '"*"' in kw_map.get("allow_origins", "") or "'*'" in kw_map.get("allow_origins", ""):
                                report.policy_findings.append(
                                    PolicyFinding(
                                        rule_id="TDS-FASTAPI-001",
                                        severity="HIGH",
                                        file=rel_path,
                                        line=node.lineno,
                                        message="CORSMiddleware allows credentials with wildcard allow_origins=['*'].",
                                    )
                                )
                            if (
                                '"*"' in kw_map.get("allow_methods", "")
                                or "'*'" in kw_map.get("allow_methods", "")
                                or '"*"' in kw_map.get("allow_headers", "")
                                or "'*'" in kw_map.get("allow_headers", "")
                            ):
                                report.policy_findings.append(
                                    PolicyFinding(
                                        rule_id="TDS-FASTAPI-001",
                                        severity="MEDIUM",
                                        file=rel_path,
                                        line=node.lineno,
                                        message=(
                                            "CORSMiddleware sets allow_credentials=True with wildcard "
                                            "allow_methods/allow_headers. Prefer explicit method and header allowlists."
                                        ),
                                    )
                                )

            # Check ORM table models & user-facing input schemas
            if isinstance(node, ast.ClassDef):
                is_table_model = any(
                    kw.arg == "table" and isinstance(kw.value, ast.Constant) and kw.value.value is True
                    for kw in node.keywords
                )
                class_fields: list[tuple[str, int]] = []
                for stmt in node.body:
                    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                        class_fields.append((stmt.target.id, stmt.lineno))

                if is_table_model:
                    sensitive_cols = [f for f, _ln in class_fields if f.lower() in SENSITIVE_MODEL_FIELDS]
                    if sensitive_cols:
                        report.sensitive_table_models[node.name] = sensitive_cols
                else:
                    # TDS-FASTAPI-006: User-facing self-service input schema exposes privileged field
                    cname_lower = node.name.lower()
                    if any(hint in cname_lower for hint in USER_SELF_SCHEMA_HINTS):
                        for fname, fline in class_fields:
                            if fname.lower() in PRIVILEGED_INPUT_FIELDS:
                                report.policy_findings.append(
                                    PolicyFinding(
                                        rule_id="TDS-FASTAPI-006",
                                        severity="HIGH",
                                        file=rel_path,
                                        line=fline,
                                        message=(
                                            f"User-facing input schema `{node.name}` accepts privileged field `{fname}`. "
                                            "Remove privileged fields from self-service DTOs to prevent mass assignment."
                                        ),
                                    )
                                )

            # TDS-FASTAPI-003: Long access token TTL
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                if node.target.id == "ACCESS_TOKEN_EXPIRE_MINUTES" and node.value is not None:
                    minutes = _eval_simple_int(node.value)
                    if minutes is not None and minutes > 1440:
                        report.policy_findings.append(
                            PolicyFinding(
                                rule_id="TDS-FASTAPI-003",
                                severity="MEDIUM",
                                file=rel_path,
                                line=node.lineno,
                                message=(
                                    f"ACCESS_TOKEN_EXPIRE_MINUTES is {minutes} minutes "
                                    f"({minutes / 1440:.1f} days). OWASP ASVS recommends short-lived "
                                    "access tokens paired with refresh token rotation."
                                ),
                            )
                        )

            # Extract route decorators & classify access tier
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in node.decorator_list:
                    if not (isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute)):
                        continue
                    method = dec.func.attr.lower()
                    if method not in HTTP_METHODS:
                        continue
                    sub_path = _const_str(dec.args[0]) if dec.args else ""
                    if sub_path is None:
                        continue
                    full_path = f"{router_prefix}{sub_path}" or "/"
                    path_params = PATH_PARAM_RE.findall(full_path)

                    resp_model = None
                    for kw in dec.keywords:
                        if kw.arg == "response_model":
                            resp_model = ast.unparse(kw.value)

                    auth_signals = _extract_auth_signals(node, dec)
                    access_tier, has_admin_guard, has_owner_check = _classify_access_tier(
                        node, auth_signals, path_params
                    )

                    # TDS-FASTAPI-005: Path-ID resource route with auth but NO visible owner/admin check
                    if (
                        auth_signals
                        and path_params
                        and not has_admin_guard
                        and not has_owner_check
                    ):
                        report.policy_findings.append(
                            PolicyFinding(
                                rule_id="TDS-FASTAPI-005",
                                severity="HIGH",
                                file=rel_path,
                                line=node.lineno,
                                message=(
                                    f"Route `{method.upper()} {full_path}` (`{node.name}`) accesses a path-ID resource "
                                    f"({', '.join(path_params)}) with authentication only, without a visible ownership "
                                    "or admin authorization check (potential BOLA/IDOR gap)."
                                ),
                            )
                        )

                    report.routes.append(
                        RouteEntry(
                            file=rel_path,
                            line=node.lineno,
                            method=method.upper(),
                            path=full_path,
                            handler=node.name,
                            has_auth_guard=bool(auth_signals),
                            access_tier=access_tier,
                            auth_signals=auth_signals,
                            path_params=path_params,
                            response_model=resp_model,
                        )
                    )

    report.security_headers_detected = sorted(detected_headers)

    # TDS-FASTAPI-002: Baseline HTTP security headers
    if not detected_headers:
        report.policy_findings.append(
            PolicyFinding(
                rule_id="TDS-FASTAPI-002",
                severity="MEDIUM",
                file=app_entry_file,
                line=1,
                message=(
                    "No baseline HTTP security headers middleware detected "
                    "(X-Content-Type-Options, X-Frame-Options, Content-Security-Policy, HSTS)."
                ),
            )
        )

    # TDS-FASTAPI-004: ORM table with sensitive columns used directly as response_model
    for route in report.routes:
        if route.response_model in report.sensitive_table_models:
            cols = ", ".join(report.sensitive_table_models[route.response_model])
            report.policy_findings.append(
                PolicyFinding(
                    rule_id="TDS-FASTAPI-004",
                    severity="HIGH",
                    file=route.file,
                    line=route.line,
                    message=(
                        f"Route `{route.method} {route.path}` uses ORM table `{route.response_model}` "
                        f"(contains sensitive columns: {cols}) directly as response_model. Use a Public DTO."
                    ),
                )
            )

    return report


def audit_fastapi_repo(target_root: Path) -> FastAPIAuditReport:
    """Run static defensive policy audit on a FastAPI codebase directory."""
    import os

    skip = {".venv", "venv", "__pycache__", ".git", "tests", "tests_external", "alembic", "node_modules", "models", "external_targets"}
    py_files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(str(target_root)):
        dirnames[:] = sorted(d for d in dirnames if d not in skip and not d.startswith(".venv"))
        for fname in sorted(filenames):
            if fname.endswith(".py"):
                py_files.append(Path(dirpath) / fname)
    source_map = {
        p.relative_to(target_root).as_posix(): p.read_text(encoding="utf-8", errors="ignore")
        for p in py_files
    }
    return audit_source_map(source_map, target_name=str(target_root))


def main() -> int:
    parser = argparse.ArgumentParser(description="Run generic FastAPI defensive policy audit v2.")
    parser.add_argument("target", type=Path, help="Path to FastAPI backend source directory")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON report")
    args = parser.parse_args()

    report = audit_fastapi_repo(args.target)
    if args.as_json:
        print(json.dumps(asdict(report), indent=2, ensure_ascii=False))
    else:
        print(report.to_markdown())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
