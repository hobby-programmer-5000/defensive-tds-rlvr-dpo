"""Polyglot Defensive Static Auditors for 7 additional app stacks + Infrastructure/IaC.

App stacks added here (extending FastAPI, Express/NestJS, Django/DRF, Spring Boot/Kotlin):
  - flask       : Python Flask (SSTI, debug mode, cookie flags, CORS, missing @login_required)
  - nextjs      : Next.js App/Pages Router (XSS, NEXT_PUBLIC secret leak, unguarded API/Server Actions, headers)
  - go_web      : Go Gin/Echo/Fiber/net/http (fmt.Sprintf SQLi, InsecureSkipVerify, template.HTML, auth middleware)
  - aspnet_core : C# ASP.NET Core (FromSqlRaw SQLi, CORS wildcard+creds, TLS bypass, missing [Authorize])
  - rails       : Ruby on Rails (SQL interpolation, params.permit!, html_safe/raw, skipped auth/CSRF)
  - laravel     : PHP Laravel (DB::raw/whereRaw SQLi, Blade {!! !!}, $guarded=[], APP_DEBUG, auth middleware)
  - rust_web    : Rust Axum/Actix/Rocket (format! SQLi, CorsLayer::permissive, invalid certs, unsafe/auth)

Cross-cutting Infrastructure & IaC guard (applicable to EVERY repository):
  - infra_iac   : Dockerfile, docker-compose, Kubernetes YAML, Terraform (.tf)
"""

from __future__ import annotations

import re
from pathlib import Path

from security.multistack_auditor import MultiStackAuditReport, MultiStackFinding, MultiStackRoute

# ---------------------------------------------------------------------------
# 1. Flask (Python)
# ---------------------------------------------------------------------------
FLASK_ROUTE_RE = re.compile(
    r"@\w+\.(?:route|get|post|put|patch|delete)\s*\(\s*['\"]([^'\"]+)['\"](?:[^)]*methods\s*=\s*\[([^\]]+)\])?",
    re.IGNORECASE,
)
FLASK_AUTH_RE = re.compile(r"@(?:login_required|jwt_required|auth_required|roles_required|permission_required)")


def audit_flask_map(source_map: dict[str, str], target_name: str = "<memory>") -> MultiStackAuditReport:
    report = MultiStackAuditReport(target_root=target_name, detected_stack="flask", files_scanned=len(source_map))
    has_cookie_httponly = False
    has_cookie_secure = False
    entry_file = next(iter(source_map), target_name)

    for rel_path, content in sorted(source_map.items()):
        if "flask" in content.lower():
            entry_file = rel_path
        if "SESSION_COOKIE_HTTPONLY" in content and "True" in content:
            has_cookie_httponly = True
        if "SESSION_COOKIE_SECURE" in content and "True" in content:
            has_cookie_secure = True

        lines = content.splitlines()
        for idx, line in enumerate(lines, start=1):
            if re.search(r"\.run\s*\([^)]*debug\s*=\s*True|\bDEBUG\s*=\s*True\b", line):
                report.findings.append(
                    MultiStackFinding(
                        stack="flask",
                        rule_id="TDS-FLASK-001",
                        severity="HIGH",
                        file=rel_path,
                        line=idx,
                        message="Flask debug=True enabled. Disable interactive debugger in non-local environments.",
                    )
                )
            if "render_template_string(" in line:
                report.findings.append(
                    MultiStackFinding(
                        stack="flask",
                        rule_id="TDS-FLASK-002",
                        severity="HIGH",
                        file=rel_path,
                        line=idx,
                        message="render_template_string() risks SSTI when given user input. Use static Jinja2 template files.",
                    )
                )
            if re.search(r"CORS\s*\([^)]*supports_credentials\s*=\s*True", line) and "origins" not in line:
                report.findings.append(
                    MultiStackFinding(
                        stack="flask",
                        rule_id="TDS-FLASK-005",
                        severity="HIGH",
                        file=rel_path,
                        line=idx,
                        message="Flask-CORS sets supports_credentials=True without explicit origins allowlist.",
                    )
                )

            m_route = FLASK_ROUTE_RE.search(line)
            if m_route:
                path = m_route.group(1)
                methods_raw = m_route.group(2)
                method = "GET"
                if methods_raw:
                    m_first = re.search(r"['\"]([A-Z]+)['\"]", methods_raw, re.IGNORECASE)
                    if m_first:
                        method = m_first.group(1).upper()
                elif any(k in line.lower() for k in (".post(", ".put(", ".patch(", ".delete(")):
                    for k in ("post", "put", "patch", "delete"):
                        if f".{k}(" in line.lower():
                            method = k.upper()
                            break
                window = "\n".join(lines[max(0, idx - 3) : min(len(lines), idx + 4)])
                m_auth = FLASK_AUTH_RE.search(window)
                has_auth = bool(m_auth)
                report.routes.append(
                    MultiStackRoute(
                        stack="flask",
                        file=rel_path,
                        line=idx,
                        method=method,
                        path=path,
                        has_auth_guard=has_auth,
                        auth_signal=m_auth.group(0) if m_auth else "",
                    )
                )
                if "<" in path and ">" in path and not has_auth:
                    report.findings.append(
                        MultiStackFinding(
                            stack="flask",
                            rule_id="TDS-FLASK-004",
                            severity="HIGH",
                            file=rel_path,
                            line=idx,
                            message=f"Flask parameterized route `{method} {path}` lacks @login_required/@jwt_required.",
                        )
                    )

    if source_map and not (has_cookie_httponly and has_cookie_secure):
        report.findings.append(
            MultiStackFinding(
                stack="flask",
                rule_id="TDS-FLASK-003",
                severity="MEDIUM",
                file=entry_file,
                line=1,
                message="Missing SESSION_COOKIE_HTTPONLY=True or SESSION_COOKIE_SECURE=True hardening.",
            )
        )
    return report


# ---------------------------------------------------------------------------
# 2. Next.js (App Router / Pages Router / Server Actions)
# ---------------------------------------------------------------------------
NEXT_API_HANDLER_RE = re.compile(r"export\s+(?:async\s+)?function\s+(GET|POST|PUT|PATCH|DELETE)\b")
NEXT_AUTH_HINTS = ("getserversession", "auth(", "getsession", "verifytoken", "currentuser", "requireauth", "cookies(")


def audit_nextjs_map(source_map: dict[str, str], target_name: str = "<memory>") -> MultiStackAuditReport:
    report = MultiStackAuditReport(target_root=target_name, detected_stack="nextjs", files_scanned=len(source_map))
    has_next_config = False
    has_security_headers = False
    config_file = next(iter(source_map), target_name)

    for rel_path, content in sorted(source_map.items()):
        lower = content.lower()
        name_lower = Path(rel_path).name.lower()
        if name_lower.startswith("next.config."):
            has_next_config = True
            config_file = rel_path
            if "x-frame-options" in lower or "content-security-policy" in lower or "x-content-type-options" in lower:
                has_security_headers = True

        lines = content.splitlines()
        is_server_action = '"use server"' in content or "'use server'" in content
        is_api_route = "/api/" in rel_path.replace("\\", "/") or rel_path.replace("\\", "/").endswith("route.ts") or rel_path.replace("\\", "/").endswith("route.js")

        if is_server_action and not any(h in lower for h in NEXT_AUTH_HINTS):
            report.findings.append(
                MultiStackFinding(
                    stack="nextjs",
                    rule_id="TDS-NEXT-003",
                    severity="HIGH",
                    file=rel_path,
                    line=1,
                    message="Next.js Server Action ('use server') has no visible session/auth verification.",
                )
            )

        for idx, line in enumerate(lines, start=1):
            if "dangerouslySetInnerHTML" in line:
                report.findings.append(
                    MultiStackFinding(
                        stack="nextjs",
                        rule_id="TDS-NEXT-001",
                        severity="HIGH",
                        file=rel_path,
                        line=idx,
                        message="dangerouslySetInnerHTML detected. Sanitize HTML via DOMPurify or use safe JSX rendering.",
                    )
                )
            if re.search(r"NEXT_PUBLIC_[A-Z0-9_]*(?:SECRET|PRIVATE|TOKEN|PASSWORD|API_KEY)", line):
                report.findings.append(
                    MultiStackFinding(
                        stack="nextjs",
                        rule_id="TDS-NEXT-002",
                        severity="HIGH",
                        file=rel_path,
                        line=idx,
                        message="Sensitive credential prefixed with NEXT_PUBLIC_ is exposed to client browser bundles.",
                    )
                )
            if re.search(r"NextResponse\.redirect\s*\([^)]*(?:req\.|request\.|searchParams)", line):
                report.findings.append(
                    MultiStackFinding(
                        stack="nextjs",
                        rule_id="TDS-NEXT-005",
                        severity="MEDIUM",
                        file=rel_path,
                        line=idx,
                        message="Unvalidated user input passed to NextResponse.redirect(). Validate against trusted origin allowlist.",
                    )
                )

            m_api = NEXT_API_HANDLER_RE.search(line)
            if m_api and is_api_route:
                method = m_api.group(1).upper()
                route_path = "/" + re.sub(r"(?:^src/|^app/|/route\.(?:ts|js)$)", "", rel_path.replace("\\", "/")).strip("/")
                has_auth = any(h in lower for h in NEXT_AUTH_HINTS)
                report.routes.append(
                    MultiStackRoute(
                        stack="nextjs",
                        file=rel_path,
                        line=idx,
                        method=method,
                        path=route_path or "/api",
                        has_auth_guard=has_auth,
                        auth_signal="session/auth" if has_auth else "",
                    )
                )
                if ("[" in rel_path or method in {"POST", "PUT", "PATCH", "DELETE"}) and not has_auth:
                    report.findings.append(
                        MultiStackFinding(
                            stack="nextjs",
                            rule_id="TDS-NEXT-003",
                            severity="HIGH",
                            file=rel_path,
                            line=idx,
                            message=f"Next.js API handler `{method} {route_path}` lacks visible auth/session guard.",
                        )
                    )

    if has_next_config and not has_security_headers:
        report.findings.append(
            MultiStackFinding(
                stack="nextjs",
                rule_id="TDS-NEXT-004",
                severity="MEDIUM",
                file=config_file,
                line=1,
                message="next.config lacks baseline security headers (X-Frame-Options, X-Content-Type-Options, CSP).",
            )
        )
    return report


# ---------------------------------------------------------------------------
# 3. Go (Gin / Echo / Fiber / Chi / net/http)
# ---------------------------------------------------------------------------
GO_ROUTE_RE = re.compile(
    r"\b\w+\.(GET|POST|PUT|PATCH|DELETE|Get|Post|Put|Patch|Delete|HandleFunc)\s*\(\s*\"([^\"]+)\"(.*)"
)
GO_SQL_SPRINTF_RE = re.compile(r"\.(?:Query|QueryRow|Exec|Raw)\s*\(\s*fmt\.Sprintf\s*\(")
GO_AUTH_HINTS = ("auth", "jwt", "middleware", "requirelogin", "verify", "bearer", "guard")


GO_FUNC_DEF_RE = re.compile(r"^\s*func\s+([A-Za-z0-9_]+)\s*\(")
GO_GROUP_ASSIGN_RE = re.compile(r"\b(\w+)\s*:=\s*\w+\.Group\s*\(\s*\"([^\"]+)\"\s*\)")
GO_GROUP_USE_AUTH_RE = re.compile(r"\b(\w+)\.Use\s*\(([^)]+)\)")
GO_REGISTER_CALL_RE = re.compile(r"(?:\w+\.)?([A-Za-z0-9_]+)\s*\(\s*(\w+)\.Group\s*\(\s*\"([^\"]+)\"\s*\)\s*\)")


def _extract_go_mounted_registers(source_map: dict[str, str]) -> dict[str, tuple[str, bool]]:
    """Track cross-file Gin/Echo group prefixes & `.Use(AuthMiddleware(true))` -> mounted RegisterFunc auth state."""
    mounted: dict[str, tuple[str, bool]] = {}
    for rel_path, content in sorted(source_map.items()):
        if rel_path.endswith("_test.go"):
            continue
        group_prefix: dict[str, str] = {}
        group_auth: dict[str, bool] = {}
        for line in content.splitlines():
            m_grp = GO_GROUP_ASSIGN_RE.search(line)
            if m_grp:
                group_prefix[m_grp.group(1)] = m_grp.group(2).rstrip("/")
            m_use = GO_GROUP_USE_AUTH_RE.search(line)
            if m_use:
                grp = m_use.group(1)
                low_line = line.lower().replace(" ", "")
                if any(h in low_line for h in ("auth", "jwt", "guard", "verify", "bearer")):
                    # Distinguish AuthMiddleware(false) (optional/anonymous) from required auth
                    if "(false)" in low_line:
                        group_auth[grp] = False
                    else:
                        group_auth[grp] = True
            m_reg = GO_REGISTER_CALL_RE.search(line)
            if m_reg:
                fn_name, grp, sub_prefix = m_reg.group(1), m_reg.group(2), m_reg.group(3)
                parent_pfx = group_prefix.get(grp, "")
                full_prefix = f"{parent_pfx}/{sub_prefix.lstrip('/')}".rstrip("/")
                mounted[fn_name] = (full_prefix, group_auth.get(grp, False))
    return mounted


def audit_go_web_map(source_map: dict[str, str], target_name: str = "<memory>") -> MultiStackAuditReport:
    report = MultiStackAuditReport(target_root=target_name, detected_stack="go_web", files_scanned=len(source_map))
    mounted_registers = _extract_go_mounted_registers(source_map)

    for rel_path, content in sorted(source_map.items()):
        lower = content.lower()
        file_has_auth_mw = bool(
            re.search(r"\.Use\s*\([^)]*(?:auth|jwt|guard|verify)", lower)
            and "(false)" not in lower.replace(" ", "")
        )
        lines = content.splitlines()
        current_func = ""

        for idx, line in enumerate(lines, start=1):
            m_fn = GO_FUNC_DEF_RE.match(line)
            if m_fn:
                current_func = m_fn.group(1)

            if GO_SQL_SPRINTF_RE.search(line):
                report.findings.append(
                    MultiStackFinding(
                        stack="go_web",
                        rule_id="TDS-GO-001",
                        severity="HIGH",
                        file=rel_path,
                        line=idx,
                        message="fmt.Sprintf() inside SQL Query/Exec/Raw detected. Use parameterized placeholders ($1 / ?).",
                    )
                )
            if re.search(r"InsecureSkipVerify\s*:\s*true", line):
                report.findings.append(
                    MultiStackFinding(
                        stack="go_web",
                        rule_id="TDS-GO-002",
                        severity="HIGH",
                        file=rel_path,
                        line=idx,
                        message="tls.Config sets InsecureSkipVerify: true, disabling TLS certificate verification.",
                    )
                )
            if "template.HTML(" in line:
                report.findings.append(
                    MultiStackFinding(
                        stack="go_web",
                        rule_id="TDS-GO-003",
                        severity="HIGH",
                        file=rel_path,
                        line=idx,
                        message="html/template.HTML() bypasses automatic HTML escaping. Sanitize before wrapping.",
                    )
                )
            if re.search(r"AllowAllOrigins\s*:\s*true", line) and "allowcredentials" in lower:
                report.findings.append(
                    MultiStackFinding(
                        stack="go_web",
                        rule_id="TDS-GO-005",
                        severity="HIGH",
                        file=rel_path,
                        line=idx,
                        message="Go CORS enables AllowAllOrigins: true alongside AllowCredentials. Restrict trusted origins.",
                    )
                )

            m_route = GO_ROUTE_RE.search(line)
            if m_route:
                raw_method = m_route.group(1)
                method = "ANY" if raw_method == "HandleFunc" else raw_method.upper()
                sub_path = m_route.group(2)
                tail = m_route.group(3).lower()
                mount_prefix, mounted_auth = mounted_registers.get(current_func, ("", False))
                full_path = f"{mount_prefix}/{sub_path.lstrip('/')}" if mount_prefix else sub_path
                full_path = re.sub(r"/+", "/", full_path) or "/"
                inline_auth = any(h in tail for h in GO_AUTH_HINTS)
                has_auth = mounted_auth or file_has_auth_mw or inline_auth
                auth_sig = (
                    "group-middleware:AuthMiddleware"
                    if mounted_auth
                    else ("middleware" if (file_has_auth_mw or inline_auth) else "")
                )
                report.routes.append(
                    MultiStackRoute(
                        stack="go_web",
                        file=rel_path,
                        line=idx,
                        method=method,
                        path=full_path,
                        has_auth_guard=has_auth,
                        auth_signal=auth_sig,
                    )
                )
                if (":" in full_path or "{" in full_path) and not has_auth:
                    report.findings.append(
                        MultiStackFinding(
                            stack="go_web",
                            rule_id="TDS-GO-004",
                            severity="HIGH",
                            file=rel_path,
                            line=idx,
                            message=f"Go parameterized route `{method} {full_path}` lacks visible auth middleware.",
                        )
                    )
    return report


# ---------------------------------------------------------------------------
# 4. ASP.NET Core (C#)
# ---------------------------------------------------------------------------
DOTNET_ROUTE_RE = re.compile(r"\[Http(Get|Post|Put|Patch|Delete)\s*(?:\(\s*\"([^\"]*)\"\s*\))?\]")
DOTNET_SQL_RAW_RE = re.compile(r"(?:FromSqlRaw|ExecuteSqlRaw)\s*\(\s*(?:\$\"|\"[^\"]*\"\s*\+)")


def audit_aspnet_core_map(source_map: dict[str, str], target_name: str = "<memory>") -> MultiStackAuditReport:
    report = MultiStackAuditReport(target_root=target_name, detected_stack="aspnet_core", files_scanned=len(source_map))

    for rel_path, content in sorted(source_map.items()):
        lower = content.lower()
        class_has_auth = bool(re.search(r"\[Authorize\b", content))
        m_prefix = re.search(r"\[Route\(\s*\"([^\"]+)\"\s*\)\]", content)
        prefix = "/" + m_prefix.group(1).strip("/") if m_prefix else ""
        lines = content.splitlines()

        if "allowanyorigin(" in lower and "allowcredentials(" in lower:
            report.findings.append(
                MultiStackFinding(
                    stack="aspnet_core",
                    rule_id="TDS-DOTNET-002",
                    severity="HIGH",
                    file=rel_path,
                    line=1,
                    message="ASP.NET Core CORS combines AllowAnyOrigin() with AllowCredentials(). Use WithOrigins().",
                )
            )

        for idx, line in enumerate(lines, start=1):
            if DOTNET_SQL_RAW_RE.search(line):
                report.findings.append(
                    MultiStackFinding(
                        stack="aspnet_core",
                        rule_id="TDS-DOTNET-001",
                        severity="HIGH",
                        file=rel_path,
                        line=idx,
                        message="String interpolation/concatenation inside FromSqlRaw/ExecuteSqlRaw. Use FromSqlInterpolated or parameters.",
                    )
                )
            if "ServerCertificateCustomValidationCallback" in line and "true" in line:
                report.findings.append(
                    MultiStackFinding(
                        stack="aspnet_core",
                        rule_id="TDS-DOTNET-003",
                        severity="HIGH",
                        file=rel_path,
                        line=idx,
                        message="ServerCertificateCustomValidationCallback unconditionally returns true (TLS verification disabled).",
                    )
                )

            m_rt = DOTNET_ROUTE_RE.search(line)
            if m_rt:
                method = m_rt.group(1).upper()
                sub = m_rt.group(2) or ""
                full_path = f"{prefix}/{sub.lstrip('/')}" if prefix else (f"/{sub.lstrip('/')}" if sub else "/")
                window = "\n".join(lines[max(0, idx - 3) : min(len(lines), idx + 3)])
                explicit_anon = "[AllowAnonymous]" in window
                has_auth = (class_has_auth or "[Authorize" in window) and not explicit_anon
                report.routes.append(
                    MultiStackRoute(
                        stack="aspnet_core",
                        file=rel_path,
                        line=idx,
                        method=method,
                        path=full_path,
                        has_auth_guard=has_auth,
                        auth_signal="[Authorize]" if has_auth else ("[AllowAnonymous]" if explicit_anon else ""),
                    )
                )
                if "{" in full_path and not has_auth:
                    report.findings.append(
                        MultiStackFinding(
                            stack="aspnet_core",
                            rule_id="TDS-DOTNET-004",
                            severity="HIGH",
                            file=rel_path,
                            line=idx,
                            message=f"ASP.NET Core endpoint `{method} {full_path}` lacks [Authorize] protection.",
                        )
                    )
    return report


# ---------------------------------------------------------------------------
# 5. Ruby on Rails
# ---------------------------------------------------------------------------
RAILS_SQL_RE = re.compile(r"\.(?:where|find_by_sql|execute|order)\s*\(\s*\"[^\"]*#\{")
RAILS_ROUTE_RE = re.compile(r"^\s*(get|post|put|patch|delete)\s+['\"]([^'\"]+)['\"]")


def audit_rails_map(source_map: dict[str, str], target_name: str = "<memory>") -> MultiStackAuditReport:
    report = MultiStackAuditReport(target_root=target_name, detected_stack="rails", files_scanned=len(source_map))

    for rel_path, content in sorted(source_map.items()):
        lines = content.splitlines()
        for idx, line in enumerate(lines, start=1):
            if RAILS_SQL_RE.search(line):
                report.findings.append(
                    MultiStackFinding(
                        stack="rails",
                        rule_id="TDS-RAILS-001",
                        severity="HIGH",
                        file=rel_path,
                        line=idx,
                        message="Ruby string interpolation inside ActiveRecord SQL method. Use placeholder array/hash syntax.",
                    )
                )
            if "params.permit!" in line:
                report.findings.append(
                    MultiStackFinding(
                        stack="rails",
                        rule_id="TDS-RAILS-002",
                        severity="HIGH",
                        file=rel_path,
                        line=idx,
                        message="params.permit! allows arbitrary mass assignment. Whitelist explicit Strong Parameters.",
                    )
                )
            if ".html_safe" in line or re.search(r"\braw\s*\(", line):
                report.findings.append(
                    MultiStackFinding(
                        stack="rails",
                        rule_id="TDS-RAILS-003",
                        severity="HIGH",
                        file=rel_path,
                        line=idx,
                        message=".html_safe / raw() bypasses Rails HTML auto-escaping (XSS risk). Use sanitize() instead.",
                    )
                )
            if re.search(r"skip_before_action\s+:(?:verify_authenticity_token|authenticate_user!)", line):
                report.findings.append(
                    MultiStackFinding(
                        stack="rails",
                        rule_id="TDS-RAILS-004",
                        severity="HIGH",
                        file=rel_path,
                        line=idx,
                        message="Controller skips CSRF or user authentication filter. Scope explicitly or use token auth.",
                    )
                )
            m_rt = RAILS_ROUTE_RE.search(line)
            if m_rt:
                report.routes.append(
                    MultiStackRoute(
                        stack="rails",
                        file=rel_path,
                        line=idx,
                        method=m_rt.group(1).upper(),
                        path=m_rt.group(2),
                        has_auth_guard=True,
                        auth_signal="controller-before_action",
                    )
                )
    return report


# ---------------------------------------------------------------------------
# 6. PHP / Laravel
# ---------------------------------------------------------------------------
LARAVEL_SQL_RE = re.compile(r"(?:DB::raw|whereRaw|orderByRaw|selectRaw)\s*\(\s*\"[^\"]*\$")
LARAVEL_ROUTE_RE = re.compile(r"Route::(get|post|put|patch|delete)\s*\(\s*['\"]([^'\"]+)['\"](.*)")


def audit_laravel_map(source_map: dict[str, str], target_name: str = "<memory>") -> MultiStackAuditReport:
    report = MultiStackAuditReport(target_root=target_name, detected_stack="laravel", files_scanned=len(source_map))

    for rel_path, content in sorted(source_map.items()):
        lower = content.lower()
        file_has_auth_group = bool(re.search(r"middleware\s*\([^)]*(?:auth|sanctum|passport)", lower))
        lines = content.splitlines()

        for idx, line in enumerate(lines, start=1):
            if LARAVEL_SQL_RE.search(line):
                report.findings.append(
                    MultiStackFinding(
                        stack="laravel",
                        rule_id="TDS-LARAVEL-001",
                        severity="HIGH",
                        file=rel_path,
                        line=idx,
                        message="Variable interpolation inside DB::raw/whereRaw detected. Use bound parameter arrays.",
                    )
                )
            if "{!!" in line and "$" in line:
                report.findings.append(
                    MultiStackFinding(
                        stack="laravel",
                        rule_id="TDS-LARAVEL-002",
                        severity="HIGH",
                        file=rel_path,
                        line=idx,
                        message="Unescaped Blade output {!! ... !!} detected (XSS risk). Use escaped {{ ... }} syntax.",
                    )
                )
            if re.search(r"\$guarded\s*=\s*\[\s*\]", line):
                report.findings.append(
                    MultiStackFinding(
                        stack="laravel",
                        rule_id="TDS-LARAVEL-003",
                        severity="HIGH",
                        file=rel_path,
                        line=idx,
                        message="Eloquent model sets $guarded = [] (unrestricted mass assignment). Define explicit $fillable.",
                    )
                )
            if re.search(r"^\s*APP_DEBUG\s*=\s*true\b", line, re.IGNORECASE):
                report.findings.append(
                    MultiStackFinding(
                        stack="laravel",
                        rule_id="TDS-LARAVEL-004",
                        severity="HIGH",
                        file=rel_path,
                        line=idx,
                        message="APP_DEBUG=true exposes Ignition stack traces and environment variables.",
                    )
                )
            m_rt = LARAVEL_ROUTE_RE.search(line)
            if m_rt:
                method = m_rt.group(1).upper()
                path = m_rt.group(2)
                tail = m_rt.group(3).lower()
                has_auth = file_has_auth_group or ("middleware" in tail and ("auth" in tail or "sanctum" in tail))
                report.routes.append(
                    MultiStackRoute(
                        stack="laravel",
                        file=rel_path,
                        line=idx,
                        method=method,
                        path=path,
                        has_auth_guard=has_auth,
                        auth_signal="middleware:auth" if has_auth else "",
                    )
                )
                if "{" in path and not has_auth:
                    report.findings.append(
                        MultiStackFinding(
                            stack="laravel",
                            rule_id="TDS-LARAVEL-004",
                            severity="HIGH",
                            file=rel_path,
                            line=idx,
                            message=f"Laravel parameterized route `{method} {path}` lacks auth/sanctum middleware.",
                        )
                    )
    return report


# ---------------------------------------------------------------------------
# 7. Rust Web (Axum / Actix-web / Rocket)
# ---------------------------------------------------------------------------
RUST_ACTIX_ROUTE_RE = re.compile(r"#\[(get|post|put|patch|delete)\(\s*\"([^\"]+)\"\s*\)\]")
RUST_AXUM_ROUTE_RE = re.compile(r"\.route\(\s*\"([^\"]+)\"\s*,\s*(get|post|put|patch|delete)\(")
RUST_SQL_FMT_RE = re.compile(r"(?:sqlx::query|diesel::sql_query)\s*\(\s*&?\s*format!\s*\(")


def audit_rust_web_map(source_map: dict[str, str], target_name: str = "<memory>") -> MultiStackAuditReport:
    report = MultiStackAuditReport(target_root=target_name, detected_stack="rust_web", files_scanned=len(source_map))

    for rel_path, content in sorted(source_map.items()):
        lower = content.lower()
        has_auth_layer = any(k in lower for k in ("authuser", "jwt", "require_auth", "from_fn(auth", "bearer"))
        lines = content.splitlines()

        for idx, line in enumerate(lines, start=1):
            if RUST_SQL_FMT_RE.search(line):
                report.findings.append(
                    MultiStackFinding(
                        stack="rust_web",
                        rule_id="TDS-RUST-001",
                        severity="HIGH",
                        file=rel_path,
                        line=idx,
                        message="format!() passed into sqlx::query / diesel::sql_query. Use .bind() parameters.",
                    )
                )
            if "CorsLayer::permissive()" in line or "Cors::permissive()" in line:
                report.findings.append(
                    MultiStackFinding(
                        stack="rust_web",
                        rule_id="TDS-RUST-002",
                        severity="HIGH",
                        file=rel_path,
                        line=idx,
                        message="Permissive CORS layer allows arbitrary origins/methods/headers. Restrict explicitly.",
                    )
                )
            if "danger_accept_invalid_certs(true)" in line:
                report.findings.append(
                    MultiStackFinding(
                        stack="rust_web",
                        rule_id="TDS-RUST-003",
                        severity="HIGH",
                        file=rel_path,
                        line=idx,
                        message="reqwest danger_accept_invalid_certs(true) disables TLS certificate validation.",
                    )
                )
            if re.search(r"\bunsafe\s*\{", line):
                report.findings.append(
                    MultiStackFinding(
                        stack="rust_web",
                        rule_id="TDS-RUST-004",
                        severity="MEDIUM",
                        file=rel_path,
                        line=idx,
                        message="unsafe block inside web service source. Audit memory safety boundaries carefully.",
                    )
                )

            m_actix = RUST_ACTIX_ROUTE_RE.search(line)
            m_axum = RUST_AXUM_ROUTE_RE.search(line)
            if m_actix or m_axum:
                method = (m_actix.group(1) if m_actix else m_axum.group(2)).upper()  # type: ignore[union-attr]
                path = m_actix.group(2) if m_actix else m_axum.group(1)  # type: ignore[union-attr]
                report.routes.append(
                    MultiStackRoute(
                        stack="rust_web",
                        file=rel_path,
                        line=idx,
                        method=method,
                        path=path,
                        has_auth_guard=has_auth_layer,
                        auth_signal="auth-extractor/layer" if has_auth_layer else "",
                    )
                )
                if ("{" in path or ":" in path) and not has_auth_layer:
                    report.findings.append(
                        MultiStackFinding(
                            stack="rust_web",
                            rule_id="TDS-RUST-004",
                            severity="HIGH",
                            file=rel_path,
                            line=idx,
                            message=f"Rust parameterized route `{method} {path}` lacks visible auth extractor/middleware.",
                        )
                    )
    return report


# ---------------------------------------------------------------------------
# 8. Cross-Cutting Infrastructure & IaC (Dockerfile, Compose, Kubernetes, Terraform)
# ---------------------------------------------------------------------------
def audit_infra_iac_map(source_map: dict[str, str], target_name: str = "<memory>") -> MultiStackAuditReport:
    report = MultiStackAuditReport(target_root=target_name, detected_stack="infra_iac", files_scanned=len(source_map))

    for rel_path, content in sorted(source_map.items()):
        name_lower = Path(rel_path).name.lower()
        lines = content.splitlines()

        # Dockerfile hardening
        if name_lower == "dockerfile" or name_lower.startswith("dockerfile.") or name_lower.endswith(".dockerfile"):
            has_non_root_user = False
            for idx, line in enumerate(lines, start=1):
                stripped = line.strip()
                if re.match(r"^USER\s+(.+)$", stripped, re.IGNORECASE):
                    user_val = stripped.split(None, 1)[1].strip().lower()
                    if user_val not in {"root", "0", "0:0"}:
                        has_non_root_user = True
                    else:
                        report.findings.append(
                            MultiStackFinding(
                                stack="infra_iac",
                                rule_id="TDS-INFRA-001",
                                severity="HIGH",
                                file=rel_path,
                                line=idx,
                                message="Dockerfile explicitly switches to root user (USER root/0). Run as non-root.",
                            )
                        )
                if re.search(r"(?:curl|wget)\s+[^|]+\|\s*(?:sh|bash)\b", stripped, re.IGNORECASE):
                    report.findings.append(
                        MultiStackFinding(
                            stack="infra_iac",
                            rule_id="TDS-INFRA-001",
                            severity="HIGH",
                            file=rel_path,
                            line=idx,
                            message="Dockerfile pipes unverified remote script directly into sh/bash.",
                        )
                    )
                if re.match(r"^ADD\s+http://", stripped, re.IGNORECASE):
                    report.findings.append(
                        MultiStackFinding(
                            stack="infra_iac",
                            rule_id="TDS-INFRA-001",
                            severity="HIGH",
                            file=rel_path,
                            line=idx,
                            message="Dockerfile ADD fetches remote content over plaintext http://.",
                        )
                    )
            if not has_non_root_user:
                report.findings.append(
                    MultiStackFinding(
                        stack="infra_iac",
                        rule_id="TDS-INFRA-001",
                        severity="MEDIUM",
                        file=rel_path,
                        line=1,
                        message="Dockerfile lacks a non-root USER instruction (container defaults to root).",
                    )
                )

        # Docker Compose hardening
        elif "docker-compose" in name_lower or name_lower in {"compose.yml", "compose.yaml"}:
            for idx, line in enumerate(lines, start=1):
                if re.search(r"^\s*privileged\s*:\s*true\b", line, re.IGNORECASE):
                    report.findings.append(
                        MultiStackFinding(
                            stack="infra_iac",
                            rule_id="TDS-INFRA-002",
                            severity="HIGH",
                            file=rel_path,
                            line=idx,
                            message="Docker Compose service sets privileged: true. Drop capabilities with cap_drop: [ALL].",
                        )
                    )
                if re.search(r"^\s*network_mode\s*:\s*['\"]?host['\"]?", line, re.IGNORECASE):
                    report.findings.append(
                        MultiStackFinding(
                            stack="infra_iac",
                            rule_id="TDS-INFRA-002",
                            severity="HIGH",
                            file=rel_path,
                            line=idx,
                            message="Docker Compose sets network_mode: host, bypassing container network isolation.",
                        )
                    )

        # Kubernetes YAML hardening
        elif (name_lower.endswith(".yml") or name_lower.endswith(".yaml")) and (
            "apiVersion:" in content and "kind:" in content
        ):
            for idx, line in enumerate(lines, start=1):
                if re.search(r"^\s*privileged\s*:\s*true\b", line):
                    report.findings.append(
                        MultiStackFinding(
                            stack="infra_iac",
                            rule_id="TDS-INFRA-003",
                            severity="HIGH",
                            file=rel_path,
                            line=idx,
                            message="Kubernetes securityContext enables privileged: true.",
                        )
                    )
                if re.search(r"^\s*allowPrivilegeEscalation\s*:\s*true\b", line):
                    report.findings.append(
                        MultiStackFinding(
                            stack="infra_iac",
                            rule_id="TDS-INFRA-003",
                            severity="HIGH",
                            file=rel_path,
                            line=idx,
                            message="Kubernetes securityContext enables allowPrivilegeEscalation: true.",
                        )
                    )
                if re.search(r"^\s*hostNetwork\s*:\s*true\b", line):
                    report.findings.append(
                        MultiStackFinding(
                            stack="infra_iac",
                            rule_id="TDS-INFRA-003",
                            severity="HIGH",
                            file=rel_path,
                            line=idx,
                            message="Kubernetes Pod sets hostNetwork: true.",
                        )
                    )
                if re.search(r"^\s*runAsNonRoot\s*:\s*false\b", line):
                    report.findings.append(
                        MultiStackFinding(
                            stack="infra_iac",
                            rule_id="TDS-INFRA-003",
                            severity="MEDIUM",
                            file=rel_path,
                            line=idx,
                            message="Kubernetes Pod explicitly sets runAsNonRoot: false.",
                        )
                    )

        # Terraform (.tf) hardening
        elif name_lower.endswith(".tf"):
            for idx, line in enumerate(lines, start=1):
                if re.search(r'acl\s*=\s*"public-read(?:-write)?"', line, re.IGNORECASE):
                    report.findings.append(
                        MultiStackFinding(
                            stack="infra_iac",
                            rule_id="TDS-INFRA-004",
                            severity="HIGH",
                            file=rel_path,
                            line=idx,
                            message="Terraform storage resource sets public-read ACL. Enforce private access.",
                        )
                    )
                if re.search(r"encrypted\s*=\s*false\b", line, re.IGNORECASE):
                    report.findings.append(
                        MultiStackFinding(
                            stack="infra_iac",
                            rule_id="TDS-INFRA-004",
                            severity="HIGH",
                            file=rel_path,
                            line=idx,
                            message="Terraform resource disables encryption at rest (encrypted = false).",
                        )
                    )
                if "0.0.0.0/0" in line:
                    ctx = "\n".join(lines[max(0, idx - 6) : min(len(lines), idx + 4)])
                    if re.search(r"\b(?:22|3306|5432|6379|27017|3389)\b", ctx):
                        report.findings.append(
                            MultiStackFinding(
                                stack="infra_iac",
                                rule_id="TDS-INFRA-004",
                                severity="HIGH",
                                file=rel_path,
                                line=idx,
                                message="Terraform security group opens admin/database port to 0.0.0.0/0.",
                            )
                        )

    return report
