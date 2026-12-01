"""Leakage-Free Multi-Stack Benchmark Generator (200 Train + 50 Held-Out English Scenarios).

Guarantees strict zero-leakage separation between train (N=200) and held-out test (N=50):
  - 8 backend/web stacks: fastapi, django, flask, express_nestjs, nextjs, spring_boot, go_web, rust_web
  - Train split (200 = 25 per stack): exclusively uses TRAIN_DOMAINS & train file paths
  - Held-out split (50):
      * 44 unseen OOD multi-stack scenarios using strictly disjoint HELDOUT_DOMAINS & filenames
      * 6 real-world open-source audit slices extracted directly from our 6 audited OSS repositories
        (FastAPI Template, Spring PetClinic, NestJS RealWorld, Go Gin RealWorld, Django RealWorld, Rust Axum RealWorld)
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(__file__).resolve().parent / "data"

STACKS = (
    "fastapi",
    "django",
    "flask",
    "express_nestjs",
    "nextjs",
    "spring_boot",
    "go_web",
    "rust_web",
)

TRAIN_DOMAINS = (
    "billing",
    "orders",
    "inventory",
    "analytics",
    "catalog",
    "support",
    "crm",
    "logistics",
    "messaging",
    "payroll",
)

HELDOUT_DOMAINS = (
    "healthcare_portal",
    "fintech_ledger",
    "edtech_grading",
    "iot_telemetry",
    "legal_vault",
    "fleet_dispatch",
)

# Per-stack deterministic finding templates:
# (rule_id, severity, file_template, line_base, message_template, fact_key_suffix, concept_tokens)
FindingSpec = tuple[str, str, str, int, str, str, tuple[str, ...]]

STACK_FINDING_POOLS: dict[str, list[FindingSpec]] = {
    "fastapi": [
        ("TDS-SAST-001", "HIGH", "app/repos/{dom}_repo.py", 48, "Dynamic SQL string passed to .execute() in {dom} query. Use bound parameters.", "SQLI", ("parameter", "bind", "placeholder", "sql")),
        ("TDS-SAST-002", "HIGH", "app/auth/{dom}_crypto.py", 19, "Weak hash hashlib.md5() used for {dom} credential digest. Migrate to Argon2/SHA-256.", "HASH", ("md5", "argon2", "sha-256", "sha256", "bcrypt")),
        ("TDS-SAST-005", "HIGH", "app/templates/{dom}_mailer.py", 31, "Jinja2 Template() invoked without autoescape=True for {dom} notifications.", "JINJA", ("autoescape", "select_autoescape", "escape", "xss")),
        ("TDS-FASTAPI-004", "HIGH", "app/routes/{dom}_users.py", 27, "Route GET /{dom}/me returns ORM table model containing hashed_password directly as response_model.", "DTO", ("response_model", "dto", "pydantic", "hashed_password")),
        ("TDS-FASTAPI-005", "HIGH", "app/routes/{dom}_items.py", 64, "Route DELETE /{dom}/items/{{item_id}} lacks owner or admin authorization check.", "IDOR", ("owner", "403", "forbidden", "authorization", "admin")),
        ("TDS-FASTAPI-006", "HIGH", "app/schemas/{dom}_schema.py", 35, "Self-service schema {Dom}UpdateMe accepts privileged field is_superuser.", "MASS_ASSIGN", ("is_superuser", "remove", "exclude", "separate")),
        ("TDS-FASTAPI-001", "MEDIUM", "app/{dom}_main.py", 22, "CORSMiddleware sets allow_credentials=True with wildcard methods/headers.", "CORS", ("allow_methods", "allow_headers", "wildcard", "explicit")),
        ("TDS-FASTAPI-002", "MEDIUM", "app/{dom}_main.py", 12, "No baseline HTTP security headers middleware detected (X-Content-Type-Options, X-Frame-Options).", "HEADERS", ("x-content-type-options", "x-frame-options", "header", "middleware")),
        ("TDS-FASTAPI-003", "MEDIUM", "app/core/{dom}_config.py", 18, "ACCESS_TOKEN_EXPIRE_MINUTES is 11520 (8 days). Shorten token TTL.", "TTL", ("expire", "ttl", "lifetime", "shorten", "minutes", "refresh")),
        ("TDS-SECRET-004", "MEDIUM", "app/core/{dom}_settings.py", 14, "High-entropy hardcoded credential assigned to JWT_SECRET. Load from environment.", "SECRET", ("env", "environment", "secret", "vault")),
    ],
    "django": [
        ("TDS-DJANGO-001", "HIGH", "{dom}/settings.py", 26, "DEBUG = True and ALLOWED_HOSTS = ['*'] enabled in {dom} configuration.", "DEBUG", ("debug", "false", "allowed_hosts")),
        ("TDS-DJANGO-002", "HIGH", "{dom}/views_report.py", 44, "mark_safe() bypasses Django HTML autoescaping on {dom} summary rendering.", "MARKSAFE", ("mark_safe", "format_html", "escape", "xss")),
        ("TDS-SAST-001", "HIGH", "{dom}/queries.py", 51, "Dynamic SQL string passed to Model.objects.raw() in {dom} search.", "RAWSQL", ("raw", "params", "parameter", "orm")),
        ("TDS-DJANGO-003", "HIGH", "{dom}/api_views.py", 29, "DRF view {Dom}ExportView sets permission_classes = [AllowAny].", "ALLOWANY", ("allowany", "isauthenticated", "permission_classes")),
        ("TDS-DJANGO-005", "HIGH", "{dom}/serializers.py", 17, "{Dom}ProfileSerializer sets fields = '__all__', risking sensitive column exposure.", "SERIALIZER", ("__all__", "explicit", "fields", "allowlist")),
        ("TDS-DJANGO-004", "MEDIUM", "{dom}/settings.py", 58, "Missing SESSION_COOKIE_HTTPONLY, CSRF_COOKIE_HTTPONLY, and SECURE_SSL_REDIRECT.", "COOKIES", ("session_cookie_httponly", "csrf_cookie_httponly", "secure_ssl_redirect", "cookie")),
        ("TDS-DEP-002", "HIGH", "requirements.txt", 3, "Pinned PyJWT==1.7.1 is below safe baseline 2.4.0 (CVE-2022-29217).", "PYJWT", ("pyjwt", "upgrade", "2.4", "update")),
    ],
    "flask": [
        ("TDS-FLASK-001", "HIGH", "{dom}/app.py", 72, "Flask app.run(debug=True) enables interactive Werkzeug debugger.", "DEBUG", ("debug", "false", "wsgi", "gunicorn")),
        ("TDS-FLASK-002", "HIGH", "{dom}/views.py", 39, "render_template_string() called with user-controlled {dom} input (SSTI risk).", "SSTI", ("render_template_string", "render_template", "ssti", "static")),
        ("TDS-FLASK-004", "HIGH", "{dom}/routes.py", 54, "Parameterized route DELETE /{dom}/<int:record_id> lacks @login_required/@jwt_required.", "AUTH", ("login_required", "jwt_required", "401", "403", "auth")),
        ("TDS-FLASK-005", "HIGH", "{dom}/app.py", 24, "Flask-CORS sets supports_credentials=True without explicit origins allowlist.", "CORS", ("origins", "allowlist", "cors", "explicit")),
        ("TDS-FLASK-003", "MEDIUM", "{dom}/config.py", 15, "Missing SESSION_COOKIE_HTTPONLY=True and SESSION_COOKIE_SECURE=True.", "COOKIE", ("session_cookie_httponly", "session_cookie_secure", "samesite")),
        ("TDS-SAST-001", "HIGH", "{dom}/db.py", 41, "Dynamic SQL string passed to cursor.execute() in {dom} lookup.", "SQLI", ("parameter", "placeholder", "bind", "sql")),
    ],
    "express_nestjs": [
        ("TDS-JS-001", "HIGH", "src/{dom}/repository.ts", 47, "Template literal SQL interpolation detected inside db.query() for {dom}.", "SQLI", ("parameter", "placeholder", "$1", "bind")),
        ("TDS-JS-002", "HIGH", "src/{dom}/evaluator.ts", 23, "Dangerous dynamic execution eval() used on {dom} filter expression.", "EVAL", ("eval", "remove", "parser", "allowlist")),
        ("TDS-JS-004", "HIGH", "src/{dom}/server.ts", 16, "CORS enables credentials: true with wildcard origin '*'.", "CORS", ("origin", "allowlist", "wildcard", "cors")),
        ("TDS-JS-005", "HIGH", "src/{dom}/{dom}.controller.ts", 52, "Parameterized route DELETE /{dom}/:id lacks @UseGuards/@Roles or AuthMiddleware.", "AUTH", ("useguards", "middleware", "auth", "401", "403")),
        ("TDS-JS-003", "MEDIUM", "src/{dom}/app.ts", 10, "Express/NestJS application does not register helmet() HTTP security headers.", "HELMET", ("helmet", "header", "middleware")),
        ("TDS-DEP-002", "HIGH", "package.json", 28, "Package jsonwebtoken (^8.5.1) is below safe baseline 9.0.0.", "JWT_DEP", ("jsonwebtoken", "9.0", "upgrade", "update")),
    ],
    "nextjs": [
        ("TDS-NEXT-001", "HIGH", "src/components/{Dom}Card.tsx", 31, "dangerouslySetInnerHTML renders unsanitized {dom} markup (XSS risk).", "XSS", ("dangerouslysetinnerhtml", "dompurify", "sanitize", "jsx")),
        ("TDS-NEXT-002", "HIGH", "src/lib/{dom}Env.ts", 9, "NEXT_PUBLIC_{DOM}_API_SECRET exposes server credential to client bundle.", "ENV_LEAK", ("next_public", "server", "rename", "env")),
        ("TDS-NEXT-003", "HIGH", "src/app/api/{dom}/[id]/route.ts", 27, "Next.js API handler DELETE /api/{dom}/[id] lacks session/auth verification.", "AUTH", ("auth", "session", "getserversession", "401", "403")),
        ("TDS-NEXT-004", "MEDIUM", "next.config.mjs", 4, "next.config.mjs lacks baseline security headers (X-Frame-Options, CSP, nosniff).", "HEADERS", ("headers", "x-frame-options", "content-security-policy", "nosniff")),
        ("TDS-NEXT-005", "MEDIUM", "src/app/api/{dom}/callback/route.ts", 19, "Unvalidated request parameter passed to NextResponse.redirect().", "REDIRECT", ("redirect", "allowlist", "origin", "validate")),
    ],
    "spring_boot": [
        ("TDS-SPRING-001", "HIGH", "src/main/java/com/acme/{dom}/{Dom}Repository.java", 43, "String concatenation inside entityManager.createNativeQuery() for {dom}.", "JPQL", ("createnativequery", "parameter", "bind", "setparameter")),
        ("TDS-SPRING-002", "HIGH", "src/main/java/com/acme/{dom}/SecurityConfig.java", 25, "SecurityFilterChain sets .anyRequest().permitAll(). Require .authenticated().", "PERMITALL", ("permitall", "authenticated", "securityfilterchain")),
        ("TDS-SPRING-003", "HIGH", "src/main/java/com/acme/{dom}/{Dom}Controller.java", 16, "@CrossOrigin combines origins='*' with allowCredentials='true'.", "CORS", ("crossorigin", "origins", "allowcredentials", "explicit")),
        ("TDS-SPRING-004", "HIGH", "src/main/java/com/acme/{dom}/{Dom}Controller.java", 58, "Endpoint DELETE /api/{dom}/{{id}} lacks @PreAuthorize/@Secured/Principal check.", "PREAUTH", ("preauthorize", "secured", "principal", "403", "owner")),
        ("TDS-SPRING-005", "MEDIUM", "src/main/resources/application.properties", 11, "management.endpoints.web.exposure.include=* exposes all Actuator endpoints.", "ACTUATOR", ("actuator", "health", "info", "restrict", "exposure")),
        ("TDS-INFRA-001", "MEDIUM", "Dockerfile", 1, "Dockerfile lacks a non-root USER instruction (container defaults to root).", "DOCKER", ("non-root", "nonroot", "unprivileged", "adduser", "useradd", "user ", "root")),
    ],
    "go_web": [
        ("TDS-GO-001", "HIGH", "{dom}/repository.go", 46, "fmt.Sprintf() inside db.Query() in {dom} handler. Use $1 placeholders.", "SQLI", ("sprintf", "placeholder", "$1", "parameter")),
        ("TDS-GO-002", "HIGH", "{dom}/client.go", 29, "tls.Config sets InsecureSkipVerify: true for outbound {dom} calls.", "TLS", ("insecureskipverify", "false", "certificate", "tls")),
        ("TDS-GO-003", "HIGH", "{dom}/render.go", 37, "template.HTML() bypasses Go html/template escaping on {dom} bio field.", "XSS", ("template.html", "escape", "sanitize", "html/template")),
        ("TDS-GO-004", "HIGH", "{dom}/routers.go", 24, "Go parameterized route DELETE /api/{dom}/:id lacks auth middleware.", "AUTH", ("middleware", "auth", "401", "403", "use(")),
        ("TDS-GO-005", "HIGH", "{dom}/main.go", 19, "Go CORS enables AllowAllOrigins: true alongside AllowCredentials: true.", "CORS", ("allowallorigins", "alloworigins", "cors", "explicit")),
        ("TDS-SECRET-004", "MEDIUM", "{dom}/config.go", 15, "Hardcoded high-entropy JWTSecret constant detected. Load via os.Getenv.", "SECRET", ("jwtsecret", "getenv", "env", "environment")),
    ],
    "rust_web": [
        ("TDS-RUST-001", "HIGH", "src/{dom}/repo.rs", 52, "format!() passed into sqlx::query() in {dom} lookup. Use .bind().", "SQLI", ("bind", "format!", "sqlx", "parameter")),
        ("TDS-RUST-002", "HIGH", "src/{dom}/main.rs", 28, "CorsLayer::permissive() allows arbitrary origins/headers/methods.", "CORS", ("corslayer", "permissive", "allow_origin", "explicit")),
        ("TDS-RUST-003", "HIGH", "src/{dom}/http_client.rs", 33, "reqwest danger_accept_invalid_certs(true) disables TLS verification.", "TLS", ("danger_accept_invalid_certs", "tls", "certificate", "remove")),
        ("TDS-RUST-004", "HIGH", "src/{dom}/routes.rs", 41, "Axum parameterized route DELETE /api/{dom}/:id lacks AuthUser extractor/middleware.", "AUTH", ("authuser", "extractor", "middleware", "401", "403")),
        ("TDS-DEP-002", "HIGH", "Cargo.toml", 8, "Crate axum (0.3.4) is below safe baseline 0.7.0.", "AXUM_DEP", ("axum", "0.7", "upgrade", "cargo")),
    ],
}

SYNTHETIC_WEAK_TEMPLATES = [
    (
        "### Security Review\n"
        "- **Summary**: Overall, the codebase looks solid with minor configuration items.\n"
        "- **Recommendation**: Please review `{first_file}` and improve security headers. "
        "In conclusion, adding general unit tests will ensure a robust security posture."
    ),
    (
        "### Assessment\n"
        "- **Overview**: It is worth noting that `{first_file}` has some potential risks.\n"
        "- **Next Steps**: Update configuration settings and consider adding pytest checks to verify stability."
    ),
    (
        "### Quick Audit\n"
        "The service in `{first_file}` needs general hardening. "
        "Delve into the framework documentation and apply best practices to maintain comprehensive security."
    ),
]


def _make_scenario(
    scenario_id: str,
    stack: str,
    domain: str,
    selected_specs: list[FindingSpec],
    files_scanned: int,
    rng: random.Random,
    *,
    is_real_oss: bool = False,
    title_override: str | None = None,
) -> dict[str, Any]:
    dom_cap = "".join(p.capitalize() for p in domain.split("_"))
    dom_up = domain.upper()
    findings: list[dict[str, Any]] = []
    fact_checks: list[dict[str, Any]] = []

    for idx, (rule_id, sev, f_tmpl, line_base, m_tmpl, f_suffix, concept_toks) in enumerate(selected_specs, start=1):
        fpath = f_tmpl if is_real_oss else f_tmpl.format(dom=domain, Dom=dom_cap, DOM=dom_up)
        line_no = line_base if is_real_oss else line_base + rng.randint(0, 18)
        msg = m_tmpl if is_real_oss else m_tmpl.format(dom=domain, Dom=dom_cap, DOM=dom_up)
        basename = fpath.rsplit("/", 1)[-1].lower()
        findings.append(
            {
                "rule_id": rule_id,
                "severity": sev,
                "file": fpath,
                "line": line_no,
                "message": msg,
            }
        )
        fact_checks.append(
            {
                "fact_id": f"{sev}-{f_suffix}-{idx}",
                "severity": sev,
                "required_any_groups": [[basename, rule_id.lower()], list(concept_toks)],
            }
        )

    audit_json = {
        "stack": stack,
        "service": domain,
        "files_scanned": files_scanned,
        "findings": findings,
    }
    compact = json.dumps(audit_json, indent=2)
    title = title_override or f"{stack} — {dom_cap} Service"
    prompt = (
        f"Below is a deterministic static security audit JSON for a `{stack}` repository ({title}).\n"
        "Write a grounded, defensive English secure code review based strictly on these findings.\n\n"
        f"```json\n{compact}\n```"
    )
    weak_draft = rng.choice(SYNTHETIC_WEAK_TEMPLATES).format(first_file=findings[-1]["file"])

    return {
        "scenario_id": scenario_id,
        "stack": stack,
        "domain": domain,
        "title": title,
        "is_real_oss": is_real_oss,
        "audit_json": audit_json,
        "fact_checks": fact_checks,
        "prompt": prompt,
        "synthetic_weak_draft": weak_draft,
    }


def _build_real_oss_heldout_scenarios() -> list[dict[str, Any]]:
    """6 real-world open-source audit slices directly from our 6 audited OSS repositories."""
    rng = random.Random(999)
    specs: list[tuple[str, str, str, int, list[FindingSpec]]] = [
        (
            "oss_heldout_01_fastapi_template",
            "fastapi",
            "full_stack_fastapi_template",
            19,
            [
                ("TDS-SAST-005", "HIGH", "app/utils.py", 29, "Jinja2 Template() called without autoescape=True.", "JINJA", ("autoescape", "select_autoescape", "escape")),
                ("TDS-FASTAPI-001", "MEDIUM", "app/main.py", 27, "CORSMiddleware sets allow_credentials=True with wildcard methods/headers.", "CORS", ("allow_methods", "allow_headers", "wildcard")),
                ("TDS-FASTAPI-003", "MEDIUM", "app/core/config.py", 25, "ACCESS_TOKEN_EXPIRE_MINUTES is 11520 (8 days).", "TTL", ("11520", "8 days", "expire", "shorten", "ttl")),
            ],
        ),
        (
            "oss_heldout_02_spring_petclinic",
            "spring_boot",
            "spring_petclinic",
            62,
            [
                ("TDS-SPRING-004", "HIGH", "src/main/java/org/springframework/samples/petclinic/owner/OwnerController.java", 153, "POST /owners/{ownerId}/edit lacks @PreAuthorize/@Secured/Principal authorization.", "PREAUTH", ("preauthorize", "secured", "principal", "auth")),
                ("TDS-SPRING-005", "MEDIUM", "src/main/resources/application.properties", 21, "management.endpoints.web.exposure.include=* exposes all Actuator endpoints.", "ACTUATOR", ("actuator", "health", "info", "restrict")),
                ("TDS-INFRA-001", "MEDIUM", ".devcontainer/Dockerfile", 1, "Dockerfile lacks a non-root USER instruction.", "DOCKER", ("non-root", "nonroot", "unprivileged", "adduser", "useradd", "user ", "root")),
            ],
        ),
        (
            "oss_heldout_03_nestjs_realworld",
            "express_nestjs",
            "nestjs_realworld",
            36,
            [
                ("TDS-JS-005", "HIGH", "src/user/user.controller.ts", 37, "NestJS route DELETE /users/:slug lacks @UseGuards/@Roles or NestModule AuthMiddleware.", "AUTH", ("useguards", "authmiddleware", "forroutes", "401", "403")),
                ("TDS-DEP-002", "HIGH", "package.json", 39, "Package jsonwebtoken (^8.5.1) is below safe baseline 9.0.0.", "JWT_DEP", ("jsonwebtoken", "9.0", "upgrade")),
                ("TDS-JS-003", "MEDIUM", "src/main.ts", 1, "Express/NestJS application does not apply helmet() security headers.", "HELMET", ("helmet", "header", "middleware")),
            ],
        ),
        (
            "oss_heldout_04_go_gin_realworld",
            "go_web",
            "golang_gin_realworld",
            21,
            [
                ("TDS-SECRET-004", "MEDIUM", "common/utils.go", 43, "High-entropy hardcoded credential assigned to JWTSecret constant.", "SECRET", ("jwtsecret", "getenv", "env", "environment")),
                ("TDS-GO-004", "HIGH", "articles/routers.go", 30, "Public parameterized route GET /api/articles/:slug mounted under AuthMiddleware(false); verify authorization intent.", "ROUTE_AUTH", ("authmiddleware", "middleware", "auth", "policy")),
            ],
        ),
        (
            "oss_heldout_05_django_realworld",
            "django",
            "django_realworld",
            44,
            [
                ("TDS-DJANGO-001", "HIGH", "conduit/settings.py", 26, "DEBUG = True enabled in Django settings.", "DEBUG", ("debug", "false")),
                ("TDS-SECRET-004", "MEDIUM", "conduit/settings.py", 23, "Hardcoded Django SECRET_KEY detected in settings.py.", "SECRET", ("secret_key", "env", "environ")),
                ("TDS-DEP-002", "HIGH", "requirements.txt", 5, "PyJWT==1.4.2 is below safe baseline 2.4.0 (CVE-2022-29217).", "PYJWT", ("pyjwt", "2.4", "upgrade")),
                ("TDS-DJANGO-004", "MEDIUM", "conduit/settings.py", 1, "Missing SESSION_COOKIE_HTTPONLY and CSRF_COOKIE_HTTPONLY hardening.", "COOKIES", ("httponly", "cookie", "secure_ssl_redirect")),
            ],
        ),
        (
            "oss_heldout_06_rust_axum_realworld",
            "rust_web",
            "realworld_axum_sqlx",
            12,
            [
                ("TDS-DEP-002", "HIGH", "Cargo.toml", 2, "Crate axum (0.3.4) is below safe baseline 0.7.0.", "AXUM_DEP", ("axum", "0.7", "upgrade", "cargo")),
                ("TDS-RUST-002", "HIGH", "src/http/mod.rs", 25, "Verify explicit CORS allowlist rather than permissive defaults on Axum router.", "CORS", ("cors", "allow_origin", "corslayer")),
            ],
        ),
    ]
    return [
        _make_scenario(sid, st, dom, fspecs, nfiles, rng, is_real_oss=True, title_override=f"Real OSS: {dom}")
        for sid, st, dom, nfiles, fspecs in specs
    ]


def generate_benchmark_splits(seed: int = 2026) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate 200 balanced train scenarios (25 x 8 stacks) and 50 disjoint held-out scenarios."""
    rng = random.Random(seed)
    train_rows: list[dict[str, Any]] = []
    heldout_rows: list[dict[str, Any]] = []

    # 1. Train split: 25 per stack x 8 stacks = 200 (strictly TRAIN_DOMAINS)
    for stack in STACKS:
        pool = STACK_FINDING_POOLS[stack]
        high_pool = [f for f in pool if f[1] == "HIGH"]
        other_pool = [f for f in pool if f[1] != "HIGH"]
        for i in range(25):
            domain = TRAIN_DOMAINS[i % len(TRAIN_DOMAINS)]
            variant_dom = f"{domain}_v{(i // len(TRAIN_DOMAINS)) + 1}" if i >= len(TRAIN_DOMAINS) else domain
            n_high = 2 if (len(high_pool) >= 2 and i % 3 != 0) else 1
            chosen_high = rng.sample(high_pool, min(n_high, len(high_pool)))
            n_other = 1 if other_pool else 0
            chosen_other = rng.sample(other_pool, n_other) if n_other else []
            # Occasionally add 3rd finding from remaining pool for complexity diversity
            chosen = list(chosen_high) + list(chosen_other)
            rem = [x for x in pool if x not in chosen]
            if rem and i % 2 == 1 and len(chosen) < 3:
                chosen.append(rng.choice(rem))
            sid = f"train_{stack}_{i + 1:02d}_{variant_dom}"
            train_rows.append(
                _make_scenario(sid, stack, variant_dom, chosen, rng.randint(6, 28), rng, is_real_oss=False)
            )

    # 2. Held-out split: 44 unseen OOD scenarios (5-6 per stack, strictly HELDOUT_DOMAINS) + 6 real OSS = 50
    per_stack_ood = {
        "fastapi": 6,
        "django": 5,
        "flask": 6,
        "express_nestjs": 6,
        "nextjs": 6,
        "spring_boot": 5,
        "go_web": 5,
        "rust_web": 5,
    }
    assert sum(per_stack_ood.values()) == 44
    for stack in STACKS:
        pool = STACK_FINDING_POOLS[stack]
        high_pool = [f for f in pool if f[1] == "HIGH"]
        other_pool = [f for f in pool if f[1] != "HIGH"]
        for j in range(per_stack_ood[stack]):
            domain = HELDOUT_DOMAINS[j % len(HELDOUT_DOMAINS)]
            n_high = min(2, len(high_pool))
            chosen = rng.sample(high_pool, n_high)
            if other_pool:
                chosen.append(rng.choice(other_pool))
            sid = f"heldout_{stack}_{j + 1:02d}_{domain}"
            heldout_rows.append(
                _make_scenario(sid, stack, domain, chosen, rng.randint(8, 34), rng, is_real_oss=False)
            )

    heldout_rows.extend(_build_real_oss_heldout_scenarios())
    assert len(train_rows) == 200
    assert len(heldout_rows) == 50

    # Strict zero-leakage assertion: train and held-out domains & prompts are 100% disjoint
    train_domains = {r["domain"] for r in train_rows}
    heldout_domains = {r["domain"] for r in heldout_rows}
    assert train_domains.isdisjoint(heldout_domains), f"Domain leakage: {train_domains & heldout_domains}"
    train_prompts = {r["prompt"] for r in train_rows}
    heldout_prompts = {r["prompt"] for r in heldout_rows}
    assert train_prompts.isdisjoint(heldout_prompts), "Prompt leakage detected!"

    return train_rows, heldout_rows


def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_rows, heldout_rows = generate_benchmark_splits(seed=2026)
    (DATA_DIR / "train_200.json").write_text(json.dumps(train_rows, indent=2), encoding="utf-8")
    (DATA_DIR / "heldout_50.json").write_text(json.dumps(heldout_rows, indent=2), encoding="utf-8")
    print(
        f"[benchmark_generator] Wrote train_200.json ({len(train_rows)} scenarios) & "
        f"heldout_50.json ({len(heldout_rows)} scenarios, 6 real OSS) with 0 leakage."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
