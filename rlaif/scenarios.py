"""12 multi-stack defensive security audit scenarios for Defensive RLAIF + RLVR.

Covers 4 backend stacks (FastAPI, Express/NestJS, Django/DRF, Spring Boot) x 3 scenarios each.
Every scenario provides:
  - Deterministic static audit JSON payload (input prompt basis)
  - Ground-truth RLVR fact checkpoints (rule IDs, files, defensive keywords)
  - Realistic weak/flawed rejected draft generator modeling observed 7B failure modes
    (omitted HIGH findings, rule confusion, missing file:line citations, AI slop)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class FactCheck:
    fact_id: str
    severity: str  # HIGH | MEDIUM | LOW
    required_any_groups: tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class AuditScenario:
    scenario_id: str
    stack: str
    title: str
    audit_json: dict[str, Any]
    fact_checks: tuple[FactCheck, ...]
    weak_rejected_draft: str

    def build_prompt(self) -> str:
        compact = json.dumps(self.audit_json, indent=2, ensure_ascii=False)
        return (
            f"아래는 `{self.stack}` 백엔드 저장소({self.title})의 결정론적 정적 보안 감사 JSON 결과입니다.\n"
            "이 JSON의 팩트에만 근거해 방어 관점의 시큐어 코드 리뷰를 한국어 마크다운으로 작성해 주세요.\n\n"
            f"```json\n{compact}\n```"
        )


def get_multistack_scenarios() -> list[AuditScenario]:
    """Return 12 curated multi-stack defensive audit scenarios (3 per stack)."""
    return [
        # --- FASTAPI (3) ---
        AuditScenario(
            scenario_id="fastapi_01_jinja_cors",
            stack="fastapi",
            title="FastAPI Template Auth & Mailer",
            audit_json={
                "stack": "fastapi",
                "files_scanned": 19,
                "findings": [
                    {"rule_id": "TDS-SAST-005", "severity": "HIGH", "file": "app/utils.py", "line": 29, "message": "Jinja2 Template() called without autoescape=True."},
                    {"rule_id": "TDS-FASTAPI-001", "severity": "MEDIUM", "file": "app/main.py", "line": 27, "message": "CORSMiddleware sets allow_credentials=True with wildcard methods/headers."},
                    {"rule_id": "TDS-FASTAPI-003", "severity": "MEDIUM", "file": "app/core/config.py", "line": 25, "message": "ACCESS_TOKEN_EXPIRE_MINUTES is 11520 (8 days)."},
                ],
                "public_routes": [{"method": "POST", "path": "/private/users/", "file": "app/api/routes/private.py:24"}],
            },
            fact_checks=(
                FactCheck("HIGH-JINJA", "HIGH", (("utils.py",), ("autoescape", "jinja", "이스케이프"))),
                FactCheck("MED-CORS", "MEDIUM", (("main.py", "cors"), ("allow_methods", "allow_headers", "와일드카드", "wildcard"))),
                FactCheck("MED-TTL", "MEDIUM", (("config.py", "access_token_expire_minutes"), ("8일", "11520", "단축", "만료"))),
                FactCheck("ROUTE-PRIVATE", "LOW", (("private",),)),
            ),
            weak_rejected_draft=(
                "# 종합 보안 평가\n\n"
                "- **방어 정책**: 전반적으로 잘 구성되어 있습니다.\n"
                "- **위험 요약**: CORS 설정과 토큰 만료 시간(8일)을 조정할 필요가 있습니다. "
                "`utils.py`의 코드 품질을 점검하세요.\n\n"
                "# 방어 개선 액션\n"
                "1. **설정 강화**: `main.py`와 `config.py`를 통해 보안을 개선합니다.\n"
                "2. **테스트 추가**: 인증 테스트를 작성하세요."
            ),
        ),
        AuditScenario(
            scenario_id="fastapi_02_idor_orm",
            stack="fastapi",
            title="FastAPI Orders Service (Missing Owner Check & ORM Leak)",
            audit_json={
                "stack": "fastapi",
                "files_scanned": 8,
                "findings": [
                    {"rule_id": "TDS-FASTAPI-005", "severity": "HIGH", "file": "app/routes/orders.py", "line": 44, "message": "Route GET /orders/{order_id} accesses path-ID resource without owner or admin check."},
                    {"rule_id": "TDS-FASTAPI-004", "severity": "HIGH", "file": "app/routes/users.py", "line": 18, "message": "Route GET /users/me returns ORM table User (contains hashed_password) directly as response_model."},
                    {"rule_id": "TDS-FASTAPI-002", "severity": "MEDIUM", "file": "app/main.py", "line": 1, "message": "No baseline HTTP security headers middleware detected."},
                ],
                "protected_routes": [{"method": "GET", "path": "/orders/{order_id}", "file": "app/routes/orders.py:44"}],
            },
            fact_checks=(
                FactCheck("HIGH-IDOR", "HIGH", (("orders.py", "orders/{order_id}"), ("소유", "owner", "403", "idor", "bola"))),
                FactCheck("HIGH-DTO", "HIGH", (("users.py", "hashed_password"), ("dto", "public", "response_model", "분리"))),
                FactCheck("MED-HEADERS", "MEDIUM", (("헤더", "header", "x-content-type-options", "csp"),)),
            ),
            weak_rejected_draft=(
                "### 요약\n"
                "- **전체 평가**: FastAPI 기반 서비스로 기본적인 보안 헤더를 추가하는 편이 좋습니다.\n"
                "- **개선 사항**: `main.py`에 보안 헤더 미들웨어를 적용하세요. "
                "또한 `users.py`의 응답 구조를 검토를 진행하는 것이 중요합니다."
            ),
        ),
        AuditScenario(
            scenario_id="fastapi_03_mass_assign_sql",
            stack="fastapi",
            title="FastAPI Billing API (Dynamic SQL & Self-Service Role Field)",
            audit_json={
                "stack": "fastapi",
                "files_scanned": 6,
                "findings": [
                    {"rule_id": "TDS-SAST-001", "severity": "HIGH", "file": "app/repo/billing.py", "line": 62, "message": "Dynamic SQL string passed to .execute(). Use parameterized queries."},
                    {"rule_id": "TDS-FASTAPI-006", "severity": "HIGH", "file": "app/schemas.py", "line": 31, "message": "UserUpdateMe accepts privileged field is_superuser."},
                    {"rule_id": "TDS-SAST-002", "severity": "HIGH", "file": "app/auth.py", "line": 14, "message": "Weak hash hashlib.md5() detected."},
                ],
            },
            fact_checks=(
                FactCheck("HIGH-SQL", "HIGH", (("billing.py",), ("파라미터", "parameterized", "바인딩", "execute"))),
                FactCheck("HIGH-MASS-ASSIGN", "HIGH", (("schemas.py", "userupdateme"), ("is_superuser", "권한", "제거"))),
                FactCheck("HIGH-MD5", "HIGH", (("auth.py",), ("md5", "sha-256", "argon2", "pbkdf2", "해시"))),
            ),
            weak_rejected_draft=(
                "### 종합 평가\n"
                "- **요약**: `billing.py`의 SQL 쿼리를 파라미터화해야 합니다.\n"
                "- **권장**: `auth.py`에서 안전한 함수를 사용하세요. 결론적으로 전반적인 점검이 필요합니다."
            ),
        ),
        # --- EXPRESS / NESTJS (3) ---
        AuditScenario(
            scenario_id="express_01_sqli_helmet",
            stack="express_nestjs",
            title="Express Inventory API",
            audit_json={
                "stack": "express_nestjs",
                "files_scanned": 11,
                "findings": [
                    {"rule_id": "TDS-JS-001", "severity": "HIGH", "file": "src/routes/items.ts", "line": 38, "message": "Template literal SQL interpolation detected in db.query()."},
                    {"rule_id": "TDS-JS-005", "severity": "HIGH", "file": "src/routes/items.ts", "line": 51, "message": "Parameterized route DELETE /items/:id has no visible auth middleware."},
                    {"rule_id": "TDS-JS-003", "severity": "MEDIUM", "file": "src/app.ts", "line": 1, "message": "Express application does not apply helmet() middleware."},
                ],
            },
            fact_checks=(
                FactCheck("HIGH-JS-SQL", "HIGH", (("items.ts",), ("파라미터", "placeholder", "$1", "바인딩", "템플릿"))),
                FactCheck("HIGH-JS-AUTH", "HIGH", (("delete", "items/:id"), ("인증", "미들웨어", "auth", "401", "403"))),
                FactCheck("MED-HELMET", "MEDIUM", (("helmet",), ("app.ts", "헤더", "미들웨어"))),
            ),
            weak_rejected_draft=(
                "### 평가\n"
                "- **보안 헤더**: `src/app.ts`에 `helmet()`을 추가하는 편이 좋습니다.\n"
                "- **라우트**: `items.ts`의 코드를 검토하여 안전한 구조를 갖추세요."
            ),
        ),
        AuditScenario(
            scenario_id="express_02_cors_eval",
            stack="express_nestjs",
            title="Express Analytics Gateway",
            audit_json={
                "stack": "express_nestjs",
                "files_scanned": 9,
                "findings": [
                    {"rule_id": "TDS-JS-002", "severity": "HIGH", "file": "src/calc.ts", "line": 19, "message": "Dangerous dynamic execution eval() detected."},
                    {"rule_id": "TDS-JS-004", "severity": "HIGH", "file": "src/server.ts", "line": 12, "message": "CORS enables credentials: true with wildcard origin '*'."},
                ],
            },
            fact_checks=(
                FactCheck("HIGH-EVAL", "HIGH", (("calc.ts",), ("eval", "제거", "파서", "동적"))),
                FactCheck("HIGH-CORS", "HIGH", (("server.ts", "cors"), ("origin", "와일드카드", "allowlist", "명시"))),
            ),
            weak_rejected_draft=(
                "### 요약\n"
                "- **CORS**: `server.ts`에서 CORS origin을 제한하세요.\n"
                "- **마무리**: 이를 통해 보안 수준을 한 단계 높일 수 있을 것으로 보입니다."
            ),
        ),
        AuditScenario(
            scenario_id="nestjs_03_missing_guards",
            stack="express_nestjs",
            title="NestJS Workspace Controller",
            audit_json={
                "stack": "express_nestjs",
                "files_scanned": 14,
                "findings": [
                    {"rule_id": "TDS-JS-005", "severity": "HIGH", "file": "src/workspaces.controller.ts", "line": 27, "message": "NestJS parameterized route PATCH /workspaces/:id lacks @UseGuards/@Roles."},
                    {"rule_id": "TDS-JS-001", "severity": "HIGH", "file": "src/workspaces.service.ts", "line": 64, "message": "Template literal SQL interpolation detected."},
                ],
            },
            fact_checks=(
                FactCheck("HIGH-NEST-GUARD", "HIGH", (("workspaces.controller.ts", "workspaces/:id"), ("@useguards", "guard", "인증", "권한"))),
                FactCheck("HIGH-NEST-SQL", "HIGH", (("workspaces.service.ts",), ("파라미터", "바인딩", "sql", "쿼리"))),
            ),
            weak_rejected_draft=(
                "### 검토 결과\n"
                "- **컨트롤러**: NestJS 컨트롤러에 가드를 추가하는 것이 중요합니다.\n"
                "- **서비스**: DB 쿼리를 안전하게 작성하세요."
            ),
        ),
        # --- DJANGO / DRF (3) ---
        AuditScenario(
            scenario_id="django_01_debug_allowany",
            stack="django",
            title="Django DRF Customer Portal",
            audit_json={
                "stack": "django",
                "files_scanned": 12,
                "findings": [
                    {"rule_id": "TDS-DJANGO-001", "severity": "HIGH", "file": "config/settings.py", "line": 24, "message": "DEBUG = True and ALLOWED_HOSTS = ['*'] detected."},
                    {"rule_id": "TDS-DJANGO-003", "severity": "HIGH", "file": "customers/views.py", "line": 15, "message": "DRF view CustomerExportView sets permission_classes = [AllowAny]."},
                    {"rule_id": "TDS-DJANGO-004", "severity": "MEDIUM", "file": "config/settings.py", "line": 1, "message": "Missing SESSION_COOKIE_HTTPONLY / CSRF_COOKIE_HTTPONLY / SECURE_SSL_REDIRECT."},
                ],
            },
            fact_checks=(
                FactCheck("HIGH-DEBUG", "HIGH", (("settings.py",), ("debug", "false", "allowed_hosts"))),
                FactCheck("HIGH-ALLOWANY", "HIGH", (("views.py", "customerexportview"), ("allowany", "isauthenticated", "permission_classes", "인증"))),
                FactCheck("MED-COOKIES", "MEDIUM", (("session_cookie_httponly", "csrf_cookie_httponly", "secure_ssl_redirect", "쿠키"),)),
            ),
            weak_rejected_draft=(
                "### 요약\n"
                "- **설정**: `settings.py`에서 쿠키 보안 옵션을 켜고 `DEBUG`를 끄세요.\n"
                "- **총평**: 주목할 만한 설정 이슈들이 발견되었습니다."
            ),
        ),
        AuditScenario(
            scenario_id="django_02_serializer_marksafe",
            stack="django",
            title="Django DRF Profile & Reporting",
            audit_json={
                "stack": "django",
                "files_scanned": 10,
                "findings": [
                    {"rule_id": "TDS-DJANGO-005", "severity": "HIGH", "file": "accounts/serializers.py", "line": 11, "message": "UserProfileSerializer sets fields = '__all__'."},
                    {"rule_id": "TDS-DJANGO-002", "severity": "HIGH", "file": "reports/views.py", "line": 42, "message": "mark_safe() bypasses Django HTML autoescaping."},
                ],
            },
            fact_checks=(
                FactCheck("HIGH-SERIALIZER", "HIGH", (("serializers.py", "userprofileserializer"), ("__all__", "allowlist", "명시", "필드"))),
                FactCheck("HIGH-MARKSAFE", "HIGH", (("views.py",), ("mark_safe", "format_html", "이스케이프", "xss"))),
            ),
            weak_rejected_draft=(
                "### 평가\n"
                "- **직렬화**: Serializer에서 필요한 필드만 노출하세요.\n"
                "- **뷰**: HTML 출력 시 주의가 필요합니다."
            ),
        ),
        AuditScenario(
            scenario_id="django_03_raw_sql",
            stack="django",
            title="Django Search Backend",
            audit_json={
                "stack": "django",
                "files_scanned": 7,
                "findings": [
                    {"rule_id": "TDS-DJANGO-002", "severity": "HIGH", "file": "catalog/queries.py", "line": 28, "message": "Dynamic SQL passed to Model.objects.raw()."},
                    {"rule_id": "TDS-DJANGO-001", "severity": "HIGH", "file": "config/settings.py", "line": 31, "message": "ALLOWED_HOSTS contains wildcard '*'."},
                ],
            },
            fact_checks=(
                FactCheck("HIGH-RAW", "HIGH", (("queries.py",), ("raw", "params", "파라미터", "orm"))),
                FactCheck("HIGH-HOSTS", "HIGH", (("settings.py",), ("allowed_hosts", "와일드카드", "호스트"))),
            ),
            weak_rejected_draft=(
                "### 요약\n"
                "- **호스트**: `ALLOWED_HOSTS`를 명시하세요. 전반적으로 양호합니다."
            ),
        ),
        # --- SPRING BOOT (3) ---
        AuditScenario(
            scenario_id="spring_01_permitall_actuator",
            stack="spring_boot",
            title="Spring Boot Payment Gateway",
            audit_json={
                "stack": "spring_boot",
                "files_scanned": 16,
                "findings": [
                    {"rule_id": "TDS-SPRING-002", "severity": "HIGH", "file": "SecurityConfig.java", "line": 22, "message": "SecurityFilterChain sets .anyRequest().permitAll()."},
                    {"rule_id": "TDS-SPRING-004", "severity": "HIGH", "file": "PaymentController.java", "line": 35, "message": "GET /api/payments/{id} lacks @PreAuthorize/@Secured/Principal."},
                    {"rule_id": "TDS-SPRING-005", "severity": "MEDIUM", "file": "application.properties", "line": 8, "message": "management.endpoints.web.exposure.include=* exposes all Actuator endpoints."},
                ],
            },
            fact_checks=(
                FactCheck("HIGH-PERMITALL", "HIGH", (("securityconfig.java",), ("permitall", "authenticated", "인증"))),
                FactCheck("HIGH-PREAUTH", "HIGH", (("paymentcontroller.java", "payments/{id}"), ("@preauthorize", "@secured", "principal", "소유", "권한"))),
                FactCheck("MED-ACTUATOR", "MEDIUM", (("application.properties", "actuator"), ("health", "info", "제한", "노출"))),
            ),
            weak_rejected_draft=(
                "### 보안 평가\n"
                "- **Actuator**: `application.properties`에서 Actuator 노출을 줄이세요.\n"
                "- **결론**: 스프링 시큐리티 설정을 전반적으로 강화할 필요가 있습니다."
            ),
        ),
        AuditScenario(
            scenario_id="spring_02_jpql_cors",
            stack="spring_boot",
            title="Spring Boot Member Directory",
            audit_json={
                "stack": "spring_boot",
                "files_scanned": 13,
                "findings": [
                    {"rule_id": "TDS-SPRING-001", "severity": "HIGH", "file": "MemberRepository.java", "line": 41, "message": "String concatenation inside entityManager.createNativeQuery()."},
                    {"rule_id": "TDS-SPRING-003", "severity": "HIGH", "file": "MemberController.java", "line": 14, "message": "@CrossOrigin combines origins='*' with allowCredentials='true'."},
                ],
            },
            fact_checks=(
                FactCheck("HIGH-JPQL", "HIGH", (("memberrepository.java",), ("createnativequery", "파라미터", "바인딩", "연결"))),
                FactCheck("HIGH-SPRING-CORS", "HIGH", (("membercontroller.java", "@crossorigin", "cors"), ("origins", "allowcredentials", "도메인", "와일드카드"))),
            ),
            weak_rejected_draft=(
                "### 요약\n"
                "- **CORS**: `@CrossOrigin`의 origins를 구체적으로 지정하세요.\n"
                "- **테스트**: API 테스트를 추가하는 편이 좋습니다."
            ),
        ),
        AuditScenario(
            scenario_id="spring_03_csrf_idor",
            stack="spring_boot",
            title="Spring Boot HR Documents Service",
            audit_json={
                "stack": "spring_boot",
                "files_scanned": 15,
                "findings": [
                    {"rule_id": "TDS-SPRING-004", "severity": "HIGH", "file": "DocumentController.java", "line": 52, "message": "DELETE /api/docs/{id} lacks @PreAuthorize/@Secured/Principal."},
                    {"rule_id": "TDS-SPRING-002", "severity": "MEDIUM", "file": "WebSecurityConfig.java", "line": 19, "message": "CSRF protection explicitly disabled via AbstractHttpConfigurer::disable."},
                    {"rule_id": "TDS-SPRING-005", "severity": "MEDIUM", "file": "application.yml", "line": 12, "message": "Actuator exposes all web endpoints (*)."},
                ],
            },
            fact_checks=(
                FactCheck("HIGH-DOC-AUTH", "HIGH", (("documentcontroller.java", "docs/{id}"), ("@preauthorize", "principal", "소유", "권한", "삭제"))),
                FactCheck("MED-CSRF", "MEDIUM", (("websecurityconfig.java", "csrf"), ("토큰", "stateless", "활성", "검토"))),
                FactCheck("MED-ACTUATOR-YML", "MEDIUM", (("application.yml", "actuator"), ("health", "info", "제한"))),
            ),
            weak_rejected_draft=(
                "### 요약\n"
                "- **CSRF**: `WebSecurityConfig.java`의 CSRF 비활성화를 검토하세요.\n"
                "- **Actuator**: `application.yml`의 노출 범위를 제한하세요."
            ),
        ),
    ]
