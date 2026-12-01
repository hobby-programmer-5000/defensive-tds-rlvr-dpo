"""Multi-stack Defensive TDS Static Auditor (FastAPI, Django/DRF, Express/NestJS, Spring Boot).

Auto-detects the backend framework of any repository and runs framework-specific
defensive security policy checks, route/auth inventory extraction, and CI gating.
"""

from __future__ import annotations

import ast
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from security.fastapi_auditor import audit_fastapi_repo


@dataclass
class MultiStackFinding:
    stack: str
    rule_id: str
    severity: str
    file: str
    line: int
    message: str


@dataclass
class MultiStackRoute:
    stack: str
    file: str
    line: int
    method: str
    path: str
    has_auth_guard: bool
    auth_signal: str


@dataclass
class MultiStackAuditReport:
    target_root: str
    detected_stack: str
    files_scanned: int
    routes: list[MultiStackRoute] = field(default_factory=list)
    findings: list[MultiStackFinding] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "target_root": self.target_root,
            "detected_stack": self.detected_stack,
            "files_scanned": self.files_scanned,
            "route_count": len(self.routes),
            "protected_route_count": sum(1 for r in self.routes if r.has_auth_guard),
            "routes": [asdict(r) for r in self.routes],
            "findings": [asdict(f) for f in self.findings],
        }

    def to_markdown(self) -> str:
        protected = sum(1 for r in self.routes if r.has_auth_guard)
        lines = [
            f"# Multi-Stack Defensive TDS Audit (`{Path(self.target_root).name}` — `{self.detected_stack}`)",
            "",
            f"- **Detected Stack:** `{self.detected_stack}`",
            f"- **Files Scanned:** {self.files_scanned}",
            f"- **Routes Discovered:** {len(self.routes)} (Protected: {protected}, Unprotected/Public: {len(self.routes) - protected})",
            f"- **Defensive Findings:** {len(self.findings)}",
            "",
            "## Findings",
        ]
        if not self.findings:
            lines.append("- No defensive policy gaps detected.")
        else:
            for item in self.findings:
                lines.append(
                    f"- **[{item.severity}] `{item.rule_id}`** (`{item.file}:{item.line}`): {item.message}"
                )
        if self.routes:
            lines.extend(
                [
                    "",
                    "## Route Inventory",
                    "| Method | Path | Protected | Auth Signal | Location |",
                    "| :--- | :--- | :---: | :--- | :--- |",
                ]
            )
            for r in self.routes:
                lines.append(
                    f"| `{r.method}` | `{r.path}` | `{r.has_auth_guard}` | `{r.auth_signal or '-'}` | `{r.file}:{r.line}` |"
                )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# 1. Express / NestJS (JavaScript / TypeScript) Defensive Auditor
# ---------------------------------------------------------------------------
JS_ROUTE_RE = re.compile(
    r"\b(?:app|router)\.(get|post|put|patch|delete)\s*\(\s*['\"`]([^'\"`]+)['\"`]\s*,(.*)",
    re.IGNORECASE,
)
NEST_ROUTE_RE = re.compile(
    r"@(Get|Post|Put|Patch|Delete)\s*\(\s*(?:['\"]([^'\"]*)['\"])?\s*\)",
)
JS_AUTH_HINTS = (
    "auth",
    "verifytoken",
    "requirelogin",
    "passport",
    "jwt",
    "guard",
    "isadmin",
    "checkrole",
    "protect",
)
JS_SQL_TEMPLATE_RE = re.compile(
    r"\.(?:query|execute)\s*\(\s*`[^`]*(?:SELECT|INSERT|UPDATE|DELETE)[^`]*\$\{",
    re.IGNORECASE,
)
JS_DANGEROUS_CALL_RE = re.compile(
    r"\b(?:eval\s*\(|new\s+Function\s*\(|exec(?:Sync)?\s*\(\s*`[^`]*\$\{)"
)
JS_CORS_WILDCARD_CRED_RE = re.compile(
    r"cors\s*\(\s*\{[^}]*(?:origin\s*:\s*['\"]\*['\"][^}]*credentials\s*:\s*true|credentials\s*:\s*true[^}]*origin\s*:\s*['\"]\*['\"])",
    re.IGNORECASE | re.DOTALL,
)


NEST_CONTROLLER_RE = re.compile(r"@Controller\s*\(\s*(?:['\"]([^'\"]*)['\"])?\s*\)")
NEST_APPLY_AUTH_RE = re.compile(
    r"\.apply\s*\(\s*[^)]*(?:Auth|Jwt|Guard|Session)[^)]*\)\s*\.forRoutes\s*\(([^;]+)\)",
    re.IGNORECASE | re.DOTALL,
)
NEST_FOR_ROUTE_OBJ_RE = re.compile(
    r"path\s*:\s*['\"]([^'\"]+)['\"][^}]*method\s*:\s*RequestMethod\.([A-Z]+)",
    re.IGNORECASE | re.DOTALL,
)


def _normalize_nest_path(raw: str) -> str:
    cleaned = "/" + raw.strip().strip("/")
    return re.sub(r"/+", "/", cleaned)


def _extract_nest_module_auth_routes(source_map: dict[str, str]) -> set[tuple[str, str]]:
    """Collect cross-file NestJS MiddlewareConsumer.apply(*Auth*).forRoutes(...) rules."""
    protected: set[tuple[str, str]] = set()
    for content in source_map.values():
        for m_apply in NEST_APPLY_AUTH_RE.finditer(content):
            block = m_apply.group(1)
            for m_obj in NEST_FOR_ROUTE_OBJ_RE.finditer(block):
                path = _normalize_nest_path(m_obj.group(1))
                method = m_obj.group(2).upper()
                protected.add((method, path))
    return protected


def audit_express_nestjs_map(source_map: dict[str, str], target_name: str = "<memory>") -> MultiStackAuditReport:
    report = MultiStackAuditReport(
        target_root=target_name,
        detected_stack="express_nestjs",
        files_scanned=len(source_map),
    )
    uses_express = False
    uses_helmet = False
    entry_file = next(iter(source_map), target_name)
    nest_module_auth_routes = _extract_nest_module_auth_routes(source_map)

    for rel_path, content in sorted(source_map.items()):
        lower = content.lower()
        if "express(" in lower or "from 'express'" in lower or 'from "express"' in lower or "require('express')" in lower:
            uses_express = True
            entry_file = rel_path
        if "helmet(" in lower or "from 'helmet'" in lower or 'from "helmet"' in lower:
            uses_helmet = True

        # Multi-line CORS check
        for m in JS_CORS_WILDCARD_CRED_RE.finditer(content):
            lineno = content.count("\n", 0, m.start()) + 1
            report.findings.append(
                MultiStackFinding(
                    stack="express_nestjs",
                    rule_id="TDS-JS-004",
                    severity="HIGH",
                    file=rel_path,
                    line=lineno,
                    message="CORS enables credentials: true with wildcard origin '*'. Restrict origins explicitly.",
                )
            )

        lines = content.splitlines()
        class_has_guard = "@useguards" in lower
        m_ctrl = NEST_CONTROLLER_RE.search(content)
        ctrl_prefix = _normalize_nest_path(m_ctrl.group(1)) if (m_ctrl and m_ctrl.group(1)) else ""
        if ctrl_prefix == "/":
            ctrl_prefix = ""
        for idx, line in enumerate(lines, start=1):
            if JS_SQL_TEMPLATE_RE.search(line):
                report.findings.append(
                    MultiStackFinding(
                        stack="express_nestjs",
                        rule_id="TDS-JS-001",
                        severity="HIGH",
                        file=rel_path,
                        line=idx,
                        message="Template literal SQL interpolation detected. Use parameterized placeholders ($1 / ?).",
                    )
                )
            if JS_DANGEROUS_CALL_RE.search(line):
                report.findings.append(
                    MultiStackFinding(
                        stack="express_nestjs",
                        rule_id="TDS-JS-002",
                        severity="HIGH",
                        file=rel_path,
                        line=idx,
                        message="Dangerous dynamic execution (eval / new Function / interpolated shell exec) detected.",
                    )
                )

            m_route = JS_ROUTE_RE.search(line)
            if m_route:
                method = m_route.group(1).upper()
                route_path = m_route.group(2)
                rest = m_route.group(3).lower()
                matched_auth = next((h for h in JS_AUTH_HINTS if h in rest), "")
                has_auth = bool(matched_auth)
                report.routes.append(
                    MultiStackRoute(
                        stack="express_nestjs",
                        file=rel_path,
                        line=idx,
                        method=method,
                        path=route_path,
                        has_auth_guard=has_auth,
                        auth_signal=matched_auth,
                    )
                )
                if ":" in route_path and not has_auth:
                    report.findings.append(
                        MultiStackFinding(
                            stack="express_nestjs",
                            rule_id="TDS-JS-005",
                            severity="HIGH",
                            file=rel_path,
                            line=idx,
                            message=(
                                f"Parameterized route `{method} {route_path}` has no visible auth middleware. "
                                "Attach authentication and ownership/RBAC middleware."
                            ),
                        )
                    )

            m_nest = NEST_ROUTE_RE.search(line)
            if m_nest:
                method = m_nest.group(1).upper()
                sub_path = (m_nest.group(2) or "").strip("/")
                if ctrl_prefix and sub_path:
                    route_path = _normalize_nest_path(f"{ctrl_prefix}/{sub_path}")
                elif ctrl_prefix:
                    route_path = ctrl_prefix
                else:
                    route_path = _normalize_nest_path(sub_path)
                window = "\n".join(lines[max(0, idx - 4) : min(len(lines), idx + 2)]).lower()
                has_decorator_guard = class_has_guard or "@useguards" in window or "@roles" in window
                has_module_guard = (
                    (method, route_path) in nest_module_auth_routes
                    or ("ALL", route_path) in nest_module_auth_routes
                )
                has_guard = has_decorator_guard or has_module_guard
                auth_sig = (
                    "@UseGuards"
                    if has_decorator_guard
                    else ("NestModule:AuthMiddleware" if has_module_guard else "")
                )
                report.routes.append(
                    MultiStackRoute(
                        stack="express_nestjs",
                        file=rel_path,
                        line=idx,
                        method=method,
                        path=route_path,
                        has_auth_guard=has_guard,
                        auth_signal=auth_sig,
                    )
                )
                if ":" in route_path and not has_guard:
                    report.findings.append(
                        MultiStackFinding(
                            stack="express_nestjs",
                            rule_id="TDS-JS-005",
                            severity="HIGH",
                            file=rel_path,
                            line=idx,
                            message=(
                                f"NestJS parameterized route `{method} {route_path}` lacks "
                                "@UseGuards/@Roles or NestModule AuthMiddleware."
                            ),
                        )
                    )

    if uses_express and not uses_helmet:
        report.findings.append(
            MultiStackFinding(
                stack="express_nestjs",
                rule_id="TDS-JS-003",
                severity="MEDIUM",
                file=entry_file,
                line=1,
                message="Express application does not apply helmet() HTTP security headers middleware.",
            )
        )
    return report


# ---------------------------------------------------------------------------
# 2. Django / DRF (Python AST) Defensive Auditor
# ---------------------------------------------------------------------------
def audit_django_map(source_map: dict[str, str], target_name: str = "<memory>") -> MultiStackAuditReport:
    report = MultiStackAuditReport(
        target_root=target_name,
        detected_stack="django",
        files_scanned=len(source_map),
    )
    settings_files_checked = 0
    has_secure_cookie_flag = False
    settings_entry = target_name

    for rel_path, source in sorted(source_map.items()):
        try:
            tree = ast.parse(source, filename=rel_path)
        except SyntaxError:
            continue

        is_settings = Path(rel_path).name == "settings.py" or "settings" in Path(rel_path).parts
        if is_settings:
            settings_files_checked += 1
            settings_entry = rel_path
            if any(k in source for k in ("SESSION_COOKIE_HTTPONLY", "CSRF_COOKIE_HTTPONLY", "SECURE_SSL_REDIRECT")):
                has_secure_cookie_flag = True

        for node in ast.walk(tree):
            # TDS-DJANGO-001: DEBUG = True or ALLOWED_HOSTS = ["*"]
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if not isinstance(target, ast.Name):
                        continue
                    if target.id == "DEBUG" and isinstance(node.value, ast.Constant) and node.value.value is True:
                        report.findings.append(
                            MultiStackFinding(
                                stack="django",
                                rule_id="TDS-DJANGO-001",
                                severity="HIGH",
                                file=rel_path,
                                line=node.lineno,
                                message="DEBUG = True detected. Disable DEBUG in production settings.",
                            )
                        )
                    if target.id == "ALLOWED_HOSTS" and '"*"' in ast.unparse(node.value) or (
                        target.id == "ALLOWED_HOSTS" and "'*'" in ast.unparse(node.value)
                    ):
                        report.findings.append(
                            MultiStackFinding(
                                stack="django",
                                rule_id="TDS-DJANGO-001",
                                severity="HIGH",
                                file=rel_path,
                                line=node.lineno,
                                message="ALLOWED_HOSTS contains wildcard '*'. Specify explicit trusted hostnames.",
                            )
                        )
                    # TDS-DJANGO-005: ModelSerializer fields = "__all__"
                    if (
                        target.id == "fields"
                        and isinstance(node.value, ast.Constant)
                        and node.value.value == "__all__"
                    ):
                        report.findings.append(
                            MultiStackFinding(
                                stack="django",
                                rule_id="TDS-DJANGO-005",
                                severity="HIGH",
                                file=rel_path,
                                line=node.lineno,
                                message="Serializer sets fields = '__all__'. Use an explicit field allowlist to prevent leaking sensitive columns.",
                            )
                        )

            # TDS-DJANGO-002: mark_safe() / .raw(dynamic) / .extra()
            if isinstance(node, ast.Call):
                fn = node.func
                fn_name = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else ""
                if fn_name == "mark_safe":
                    report.findings.append(
                        MultiStackFinding(
                            stack="django",
                            rule_id="TDS-DJANGO-002",
                            severity="HIGH",
                            file=rel_path,
                            line=node.lineno,
                            message="mark_safe() bypasses Django HTML autoescaping. Prefer format_html() with parameters.",
                        )
                    )
                if fn_name == "raw" and node.args and isinstance(node.args[0], (ast.JoinedStr, ast.BinOp)):
                    report.findings.append(
                        MultiStackFinding(
                            stack="django",
                            rule_id="TDS-DJANGO-002",
                            severity="HIGH",
                            file=rel_path,
                            line=node.lineno,
                            message="Dynamic SQL passed to .raw(). Pass parameterized placeholders via params=[...].",
                        )
                    )

            # TDS-DJANGO-003: DRF Views & permission_classes audit
            if isinstance(node, ast.ClassDef):
                bases = " ".join(ast.unparse(b) for b in node.bases)
                if any(v in bases for v in ("APIView", "ViewSet", "GenericAPIView")):
                    perm_text = ""
                    for stmt in node.body:
                        if isinstance(stmt, ast.Assign):
                            for t in stmt.targets:
                                if isinstance(t, ast.Name) and t.id == "permission_classes":
                                    perm_text = ast.unparse(stmt.value)
                    has_auth = bool(perm_text) and "AllowAny" not in perm_text
                    report.routes.append(
                        MultiStackRoute(
                            stack="django",
                            file=rel_path,
                            line=node.lineno,
                            method="VIEW",
                            path=node.name,
                            has_auth_guard=has_auth,
                            auth_signal=perm_text or "default",
                        )
                    )
                    if "AllowAny" in perm_text and not any(
                        k in node.name.lower() for k in ("login", "register", "registration", "signin", "signup", "token")
                    ):
                        report.findings.append(
                            MultiStackFinding(
                                stack="django",
                                rule_id="TDS-DJANGO-003",
                                severity="HIGH",
                                file=rel_path,
                                line=node.lineno,
                                message=f"DRF view `{node.name}` explicitly sets AllowAny in permission_classes. Verify intention.",
                            )
                        )

    if settings_files_checked > 0 and not has_secure_cookie_flag:
        report.findings.append(
            MultiStackFinding(
                stack="django",
                rule_id="TDS-DJANGO-004",
                severity="MEDIUM",
                file=settings_entry,
                line=1,
                message="Django settings lack explicit SESSION_COOKIE_HTTPONLY / CSRF_COOKIE_HTTPONLY / SECURE_SSL_REDIRECT hardening.",
            )
        )
    return report


# ---------------------------------------------------------------------------
# 3. Spring Boot (Java + application.properties/yml) Defensive Auditor
# ---------------------------------------------------------------------------
SPRING_MAPPING_RE = re.compile(
    r"@(Get|Post|Put|Patch|Delete|Request)Mapping\s*(?:\(\s*(?:value\s*=\s*)?\"([^\"]*)\")?"
)
SPRING_CLASS_PREFIX_RE = re.compile(r"@RequestMapping\s*\(\s*(?:value\s*=\s*)?\"([^\"]+)\"")
SPRING_SQL_CONCAT_RE = re.compile(
    r"\b(?:createQuery|createNativeQuery|jdbcTemplate\.\w+)\s*\([^;\n]*\+"
)
SPRING_CSRF_DISABLE_RE = re.compile(r"\.csrf\s*\(\s*(?:AbstractHttpConfigurer::disable|[^)]*disable\s*\(\s*\))")
SPRING_PERMIT_ALL_ANY_RE = re.compile(r"\.anyRequest\s*\(\s*\)\s*\.permitAll\s*\(\s*\)")
SPRING_CORS_WILDCARD_RE = re.compile(
    r"@CrossOrigin\s*\([^)]*(?:origins\s*=\s*\"\*\"[^)]*allowCredentials\s*=\s*\"true\"|allowCredentials\s*=\s*\"true\"[^)]*origins\s*=\s*\"\*\")",
    re.IGNORECASE,
)


def audit_spring_boot_map(source_map: dict[str, str], target_name: str = "<memory>") -> MultiStackAuditReport:
    report = MultiStackAuditReport(
        target_root=target_name,
        detected_stack="spring_boot",
        files_scanned=len(source_map),
    )

    for rel_path, content in sorted(source_map.items()):
        lower_name = Path(rel_path).name.lower()
        lines = content.splitlines()

        # Check application.properties / application.yml for exposed actuator endpoints
        if lower_name.endswith((".properties", ".yml", ".yaml")):
            for idx, line in enumerate(lines, start=1):
                if "management.endpoints.web.exposure.include" in line and "*" in line:
                    report.findings.append(
                        MultiStackFinding(
                            stack="spring_boot",
                            rule_id="TDS-SPRING-005",
                            severity="MEDIUM",
                            file=rel_path,
                            line=idx,
                            message="Spring Boot Actuator exposes all endpoints (`*`). Allowlist only health/info.",
                        )
                    )
            continue

        class_prefix_match = SPRING_CLASS_PREFIX_RE.search(content)
        class_prefix = class_prefix_match.group(1).rstrip("/") if class_prefix_match else ""
        class_has_auth = bool(
            re.search(r"@(?:PreAuthorize|Secured|RolesAllowed)\b", content[: class_prefix_match.end() + 120] if class_prefix_match else "")
        )

        for idx, line in enumerate(lines, start=1):
            if SPRING_SQL_CONCAT_RE.search(line):
                report.findings.append(
                    MultiStackFinding(
                        stack="spring_boot",
                        rule_id="TDS-SPRING-001",
                        severity="HIGH",
                        file=rel_path,
                        line=idx,
                        message="String concatenation inside JPA/JDBC query detected. Use bind parameters (?1 / :param).",
                    )
                )
            if SPRING_CSRF_DISABLE_RE.search(line):
                report.findings.append(
                    MultiStackFinding(
                        stack="spring_boot",
                        rule_id="TDS-SPRING-002",
                        severity="MEDIUM",
                        file=rel_path,
                        line=idx,
                        message="Spring Security CSRF protection explicitly disabled. Verify stateless token-only API usage.",
                    )
                )
            if SPRING_PERMIT_ALL_ANY_RE.search(line):
                report.findings.append(
                    MultiStackFinding(
                        stack="spring_boot",
                        rule_id="TDS-SPRING-002",
                        severity="HIGH",
                        file=rel_path,
                        line=idx,
                        message="SecurityFilterChain sets .anyRequest().permitAll(). Require .authenticated() by default.",
                    )
                )
            if SPRING_CORS_WILDCARD_RE.search(line):
                report.findings.append(
                    MultiStackFinding(
                        stack="spring_boot",
                        rule_id="TDS-SPRING-003",
                        severity="HIGH",
                        file=rel_path,
                        line=idx,
                        message="@CrossOrigin combines origins='*' with allowCredentials='true'. Restrict trusted origins.",
                    )
                )

            m_map = SPRING_MAPPING_RE.search(line)
            if m_map and "class " not in "\n".join(lines[idx : min(len(lines), idx + 3)]):
                method = m_map.group(1).upper()
                sub = m_map.group(2) or ""
                full_path = f"{class_prefix}/{sub.lstrip('/')}" if class_prefix else (sub or "/")
                context_window = "\n".join(lines[max(0, idx - 4) : min(len(lines), idx + 4)])
                auth_match = re.search(
                    r"(@PreAuthorize|@Secured|@RolesAllowed|@AuthenticationPrincipal|\bPrincipal\b|\bAuthentication\b)",
                    context_window,
                )
                has_auth = class_has_auth or bool(auth_match)
                report.routes.append(
                    MultiStackRoute(
                        stack="spring_boot",
                        file=rel_path,
                        line=idx,
                        method=method,
                        path=full_path,
                        has_auth_guard=has_auth,
                        auth_signal=auth_match.group(1) if auth_match else ("class-level" if class_has_auth else ""),
                    )
                )
                if "{" in full_path and "}" in full_path and not has_auth:
                    report.findings.append(
                        MultiStackFinding(
                            stack="spring_boot",
                            rule_id="TDS-SPRING-004",
                            severity="HIGH",
                            file=rel_path,
                            line=idx,
                            message=(
                                f"Spring endpoint `{method} {full_path}` accesses a path-ID resource without "
                                "@PreAuthorize/@Secured/Principal authorization context."
                            ),
                        )
                    )

    return report


# ---------------------------------------------------------------------------
# Auto-Detection (Single & Polyglot) & Unified 11-Stack + Infra/IaC Entry Point
# ---------------------------------------------------------------------------
SKIP_DIRS = {
    ".venv",
    ".venv-external",
    ".venv-dpo",
    "venv",
    "node_modules",
    "dist",
    "build",
    "target",
    ".git",
    "__pycache__",
    ".pytest_cache",
    "tests",
    "tests_external",
    "alembic",
    "models",
    "external_targets",
    "reports",
}

SUPPORTED_APP_STACKS: tuple[str, ...] = (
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
)
SUPPORTED_STACKS: tuple[str, ...] = SUPPORTED_APP_STACKS + ("infra_iac",)


TEST_FILE_PATTERNS = ("*_test.go", "*.spec.ts", "*.test.ts", "*.spec.js", "*.test.js", "*Test.java", "*Tests.cs", "*_spec.rb", "*Test.php")


def _collect_files(target_root: Path, globs: tuple[str, ...]) -> list[Path]:
    import fnmatch
    import os

    found: list[Path] = []
    root_str = str(target_root)
    for dirpath, dirnames, filenames in os.walk(root_str):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".venv"))
        for fname in sorted(filenames):
            if any(fnmatch.fnmatch(fname, tp) for tp in TEST_FILE_PATTERNS):
                continue
            if any(fnmatch.fnmatch(fname, g) for g in globs):
                found.append(Path(dirpath) / fname)
    return found


def _read_source_map(target_root: Path, files: list[Path]) -> dict[str, str]:
    return {
        p.relative_to(target_root).as_posix(): p.read_text(encoding="utf-8", errors="ignore")
        for p in files
        if p.stat().st_size <= 512_000
    }


def detect_stacks(target_root: Path, *, include_infra: bool = True) -> list[str]:
    """Detect ALL backend/web stacks (and optional infra/IaC) present in a polyglot repository."""
    detected: list[str] = []

    java_kt = _collect_files(target_root, ("*.java", "*.kt"))
    if java_kt:
        detected.append("spring_boot")

    go_files = _collect_files(target_root, ("*.go",))
    if go_files:
        detected.append("go_web")

    cs_files = _collect_files(target_root, ("*.cs",))
    if cs_files:
        detected.append("aspnet_core")

    rb_files = _collect_files(target_root, ("*.rb",))
    if rb_files:
        detected.append("rails")

    php_files = _collect_files(target_root, ("*.php",))
    if php_files:
        detected.append("laravel")

    rs_files = _collect_files(target_root, ("*.rs",))
    if rs_files:
        detected.append("rust_web")

    js_ts_files = _collect_files(target_root, ("*.ts", "*.tsx", "*.js", "*.jsx", "*.mjs"))
    if js_ts_files:
        next_configs = _collect_files(target_root, ("next.config.*",))
        pkg_jsons = _collect_files(target_root, ("package.json",))
        pkg_text = "\n".join(p.read_text(encoding="utf-8", errors="ignore")[:4000] for p in pkg_jsons[:5]).lower()
        is_next = bool(next_configs) or '"next"' in pkg_text
        if is_next:
            detected.append("nextjs")
        if (not is_next) or any(k in pkg_text for k in ('"express"', '"@nestjs/', '"fastify"', '"koa"')):
            detected.append("express_nestjs")

    py_files = _collect_files(target_root, ("*.py",))
    if py_files:
        py_sample = "\n".join(p.read_text(encoding="utf-8", errors="ignore")[:2500] for p in py_files[:25])
        py_lower = py_sample.lower()
        if "from django" in py_sample or "import django" in py_sample or "rest_framework" in py_sample:
            detected.append("django")
        if "from flask" in py_lower or "import flask" in py_lower:
            detected.append("flask")
        if "fastapi" in py_lower or (not any(s in detected for s in ("django", "flask")) and not detected):
            detected.append("fastapi")

    if include_infra:
        infra_files = _collect_files(
            target_root,
            ("Dockerfile", "Dockerfile.*", "*.dockerfile", "*compose*.yml", "*compose*.yaml", "*.tf", "*.yml", "*.yaml"),
        )
        has_real_infra = False
        for p in infra_files[:30]:
            nl = p.name.lower()
            if "dockerfile" in nl or "compose" in nl or nl.endswith(".tf"):
                has_real_infra = True
                break
            if nl.endswith((".yml", ".yaml")):
                head = p.read_text(encoding="utf-8", errors="ignore")[:500]
                if "apiVersion:" in head and "kind:" in head:
                    has_real_infra = True
                    break
        if has_real_infra:
            detected.append("infra_iac")

    return detected or ["fastapi"]


def detect_stack(target_root: Path) -> str:
    """Return the primary detected stack (backwards-compatible single-stack helper)."""
    stacks = detect_stacks(target_root, include_infra=False)
    return stacks[0]


def audit_repository_multistack(target_root: Path, stack: str = "auto") -> MultiStackAuditReport:
    """Audit any of the 11 supported app stacks or infra_iac (auto-detected or explicitly chosen)."""
    from security.polyglot_auditors import (
        audit_aspnet_core_map,
        audit_flask_map,
        audit_go_web_map,
        audit_infra_iac_map,
        audit_laravel_map,
        audit_nextjs_map,
        audit_rails_map,
        audit_rust_web_map,
    )

    chosen = detect_stack(target_root) if stack == "auto" else stack

    if chosen == "fastapi":
        fa_report = audit_fastapi_repo(target_root)
        return MultiStackAuditReport(
            target_root=str(target_root),
            detected_stack="fastapi",
            files_scanned=fa_report.files_scanned,
            routes=[
                MultiStackRoute(
                    stack="fastapi",
                    file=r.file,
                    line=r.line,
                    method=r.method,
                    path=r.path,
                    has_auth_guard=r.has_auth_guard,
                    auth_signal=f"{r.access_tier}: {', '.join(r.auth_signals)}" if r.auth_signals else r.access_tier,
                )
                for r in fa_report.routes
            ],
            findings=[
                MultiStackFinding(
                    stack="fastapi",
                    rule_id=f.rule_id,
                    severity=f.severity,
                    file=f.file,
                    line=f.line,
                    message=f.message,
                )
                for f in fa_report.policy_findings
            ],
        )

    dispatch_table: dict[str, tuple[tuple[str, ...], object]] = {
        "express_nestjs": (("*.ts", "*.js", "*.mjs"), audit_express_nestjs_map),
        "django": (("*.py",), audit_django_map),
        "flask": (("*.py",), audit_flask_map),
        "nextjs": (("*.ts", "*.tsx", "*.js", "*.jsx", "next.config.*"), audit_nextjs_map),
        "spring_boot": (("*.java", "*.kt", "application*.properties", "application*.yml", "application*.yaml"), audit_spring_boot_map),
        "go_web": (("*.go",), audit_go_web_map),
        "aspnet_core": (("*.cs",), audit_aspnet_core_map),
        "rails": (("*.rb", "*.erb"), audit_rails_map),
        "laravel": (("*.php", "*.blade.php", ".env*"), audit_laravel_map),
        "rust_web": (("*.rs",), audit_rust_web_map),
        "infra_iac": (("Dockerfile", "Dockerfile.*", "*.dockerfile", "*compose*.yml", "*compose*.yaml", "*.tf", "*.yml", "*.yaml"), audit_infra_iac_map),
    }

    if chosen not in dispatch_table:
        raise ValueError(f"Unsupported stack: {chosen}. Supported: {SUPPORTED_STACKS}")

    globs, auditor_fn = dispatch_table[chosen]
    smap = _read_source_map(target_root, _collect_files(target_root, globs))
    return auditor_fn(smap, str(target_root))  # type: ignore[operator]


def audit_polyglot_repository(
    target_root: Path,
    *,
    stacks: list[str] | None = None,
    include_infra: bool = True,
    custom_rules_path: Path | None = None,
) -> dict:
    """Audit ALL stacks detected in a polyglot repository + infra/IaC + custom YAML rules."""
    from security.custom_rules import findings_to_dicts, scan_with_custom_rules

    active_stacks = stacks if stacks is not None else detect_stacks(target_root, include_infra=include_infra)
    merged_routes: list[dict] = []
    merged_findings: list[dict] = []
    total_files = 0
    per_stack_counts: dict[str, int] = {}

    for st in active_stacks:
        sub = audit_repository_multistack(target_root, stack=st)
        total_files += sub.files_scanned
        per_stack_counts[st] = len(sub.findings)
        merged_routes.extend(asdict(r) for r in sub.routes)
        merged_findings.extend(asdict(f) for f in sub.findings)

    custom_findings = scan_with_custom_rules(target_root, rules_path=custom_rules_path)
    custom_dicts = findings_to_dicts(custom_findings)

    return {
        "target_root": str(target_root),
        "detected_stack": "+".join(active_stacks),
        "detected_stacks": active_stacks,
        "files_scanned": total_files,
        "route_count": len(merged_routes),
        "protected_route_count": sum(1 for r in merged_routes if r.get("has_auth_guard")),
        "per_stack_finding_counts": per_stack_counts,
        "routes": merged_routes,
        "findings": merged_findings,
        "custom_rule_findings": custom_dicts,
    }
