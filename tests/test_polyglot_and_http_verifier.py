"""Comprehensive offline + real-loopback tests for Polyglot 11-Stack, Infra/IaC, 8-Eco Deps, YAML Rules & Runtime HTTP Verifier.

Zero paid API calls and zero external network access.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from cli.main import main as tds_main
from generator.multistack_test_generator import generate_multistack_tests, generate_polyglot_tests
from sandbox.runtime_http_verifier import (
    ContractRoute,
    load_routes_from_openapi,
    verify_http_service,
)
from security.custom_rules import scan_with_custom_rules
from security.dependency_guard import audit_dependencies
from security.multistack_auditor import audit_polyglot_repository, detect_stacks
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


def test_seven_new_app_stack_auditors_detect_vulnerable_patterns():
    # 1. Flask
    fl = audit_flask_map(
        {
            "app.py": (
                "from flask import Flask, render_template_string\n"
                "from flask_cors import CORS\n"
                "app = Flask(__name__)\n"
                "CORS(app, supports_credentials=True)\n"
                "@app.route('/items/<int:item_id>')\n"
                "def get_item(item_id): return render_template_string(str(item_id))\n"
                "app.run(debug=True)\n"
            )
        }
    )
    assert {"TDS-FLASK-001", "TDS-FLASK-002", "TDS-FLASK-003", "TDS-FLASK-004", "TDS-FLASK-005"} <= {
        f.rule_id for f in fl.findings
    }

    # 2. Next.js
    nx = audit_nextjs_map(
        {
            "next.config.mjs": "export default { reactStrictMode: true };\n",
            "src/app/api/orders/[id]/route.ts": (
                "import { NextResponse } from 'next/server';\n"
                "export async function DELETE(req: Request) { return NextResponse.redirect(req.url); }\n"
            ),
            "src/components/Banner.tsx": (
                "const k = process.env.NEXT_PUBLIC_JWT_SECRET;\n"
                "export default () => <div dangerouslySetInnerHTML={{ __html: k }} />;\n"
            ),
        }
    )
    assert {"TDS-NEXT-001", "TDS-NEXT-002", "TDS-NEXT-003", "TDS-NEXT-004", "TDS-NEXT-005"} <= {
        f.rule_id for f in nx.findings
    }

    # 3. Go Web
    go = audit_go_web_map(
        {
            "main.go": (
                'package main\n'
                'func main() {\n'
                '  cfg := &tls.Config{InsecureSkipVerify: true}\n'
                '  db.Query(fmt.Sprintf("SELECT * FROM users WHERE id=%s", id))\n'
                '  _ = template.HTML(input)\n'
                '  r.DELETE("/orders/:id", deleteOrder)\n'
                '  corsCfg := cors.Config{AllowAllOrigins: true, AllowCredentials: true}\n'
                '}\n'
            )
        }
    )
    assert {"TDS-GO-001", "TDS-GO-002", "TDS-GO-003", "TDS-GO-004", "TDS-GO-005"} <= {
        f.rule_id for f in go.findings
    }

    # 4. ASP.NET Core
    dn = audit_aspnet_core_map(
        {
            "OrdersController.cs": (
                'builder.AllowAnyOrigin().AllowCredentials();\n'
                'handler.ServerCertificateCustomValidationCallback = (m, c, ch, e) => true;\n'
                '[Route("api/orders")]\n'
                'public class OrdersController {\n'
                '  [HttpGet("{id}")]\n'
                '  public IActionResult Get(string id) { return Ok(ctx.Orders.FromSqlRaw($"SELECT * FROM Orders WHERE Id={id}")); }\n'
                '}\n'
            )
        }
    )
    assert {"TDS-DOTNET-001", "TDS-DOTNET-002", "TDS-DOTNET-003", "TDS-DOTNET-004"} <= {
        f.rule_id for f in dn.findings
    }

    # 5. Ruby on Rails
    rb = audit_rails_map(
        {
            "app/controllers/users_controller.rb": (
                "class UsersController < ApplicationController\n"
                "  skip_before_action :authenticate_user!\n"
                '  def index; @u = User.where("email = #{params[:email]}"); end\n'
                "  def update; current_user.update(params.permit!); end\n"
                "  def show; render inline: @bio.html_safe; end\n"
                "end\n"
            )
        }
    )
    assert {"TDS-RAILS-001", "TDS-RAILS-002", "TDS-RAILS-003", "TDS-RAILS-004"} <= {
        f.rule_id for f in rb.findings
    }

    # 6. PHP / Laravel
    lv = audit_laravel_map(
        {
            ".env": "APP_DEBUG=true\n",
            "app/Models/User.php": "class User extends Model { protected $guarded = []; }\n",
            "routes/api.php": (
                'Route::delete("/orders/{id}", function($id) {\n'
                '  return DB::raw("SELECT * FROM orders WHERE id=$id");\n'
                "});\n"
            ),
            "resources/views/profile.blade.php": "<div>{!! $bio !!}</div>\n",
        }
    )
    assert {"TDS-LARAVEL-001", "TDS-LARAVEL-002", "TDS-LARAVEL-003", "TDS-LARAVEL-004"} <= {
        f.rule_id for f in lv.findings
    }

    # 7. Rust Web (Axum / Actix)
    rs = audit_rust_web_map(
        {
            "src/main.rs": (
                'let cors = CorsLayer::permissive();\n'
                'let cli = reqwest::Client::builder().danger_accept_invalid_certs(true).build();\n'
                'sqlx::query(&format!("SELECT * FROM users WHERE id = {}", id));\n'
                'unsafe { ptr::read(x) }\n'
                'let app = Router::new().route("/orders/:id", delete(del_order));\n'
            )
        }
    )
    assert {"TDS-RUST-001", "TDS-RUST-002", "TDS-RUST-003", "TDS-RUST-004"} <= {
        f.rule_id for f in rs.findings
    }


def test_infra_iac_auditor_covers_docker_compose_k8s_and_terraform():
    rep = audit_infra_iac_map(
        {
            "Dockerfile": "FROM python:3.12\nRUN curl -fsSL https://example.com/install.sh | bash\n",
            "docker-compose.yml": "services:\n  api:\n    privileged: true\n    network_mode: host\n",
            "k8s/deploy.yaml": (
                "apiVersion: apps/v1\nkind: Deployment\nspec:\n  template:\n    spec:\n"
                "      hostNetwork: true\n      containers:\n        - securityContext:\n"
                "            privileged: true\n            allowPrivilegeEscalation: true\n"
            ),
            "infra/main.tf": (
                'resource "aws_security_group" "db" {\n  from_port = 5432\n  cidr_blocks = ["0.0.0.0/0"]\n}\n'
                'resource "aws_s3_bucket" "b" { acl = "public-read"\n encrypted = false }\n'
            ),
        }
    )
    assert {"TDS-INFRA-001", "TDS-INFRA-002", "TDS-INFRA-003", "TDS-INFRA-004"} <= {
        f.rule_id for f in rep.findings
    }


def test_dependency_guard_eight_ecosystems_go_rust_dotnet_ruby_php(tmp_path: Path):
    (tmp_path / "go.mod").write_text(
        "module example.com/svc\nrequire (\n\tgithub.com/gin-gonic/gin v1.8.0\n\tgolang.org/x/crypto v0.14.0\n)\n",
        encoding="utf-8",
    )
    (tmp_path / "Cargo.toml").write_text(
        '[package]\nname = "svc"\n[dependencies]\nactix-web = "4.3.0"\nserde = "*"\n',
        encoding="utf-8",
    )
    (tmp_path / "Service.csproj").write_text(
        '<Project><ItemGroup><PackageReference Include="Newtonsoft.Json" Version="12.0.3" /></ItemGroup></Project>',
        encoding="utf-8",
    )
    (tmp_path / "Gemfile").write_text(
        'source "https://rubygems.org"\ngem "rails", "6.1.7"\n',
        encoding="utf-8",
    )
    (tmp_path / "composer.json").write_text(
        json.dumps({"require": {"laravel/framework": "9.52.0"}}),
        encoding="utf-8",
    )

    rep = audit_dependencies(tmp_path)
    ecosystems = {c.ecosystem for c in rep.components}
    assert {"go", "cargo", "nuget", "bundler", "composer"} <= ecosystems
    high_findings = [f for f in rep.findings if f.severity == "HIGH"]
    assert len(high_findings) >= 5
    assert any(f.rule_id == "TDS-DEP-003" for f in rep.findings)


def test_polyglot_monorepo_end_to_end_audit_custom_rules_and_testgen(tmp_path: Path):
    # Polyglot monorepo: Next.js frontend + Go backend + Dockerfile + GraphQL custom rule
    (tmp_path / "web").mkdir()
    (tmp_path / "web" / "package.json").write_text('{"dependencies":{"next":"14.2.15"}}', encoding="utf-8")
    (tmp_path / "web" / "next.config.mjs").write_text("export default {};\n", encoding="utf-8")
    (tmp_path / "web" / "graphql.ts").write_text("export const srv = { introspection: true };\n", encoding="utf-8")

    (tmp_path / "api").mkdir()
    (tmp_path / "api" / "go.mod").write_text("module demo/api\nrequire github.com/gin-gonic/gin v1.9.1\n", encoding="utf-8")
    (tmp_path / "api" / "main.go").write_text(
        'package main\nfunc main() { r.GET("/orders/:id", authMiddleware, getOrder) }\n',
        encoding="utf-8",
    )
    (tmp_path / "Dockerfile").write_text("FROM golang:1.22\nCMD [\"./api\"]\n", encoding="utf-8")

    detected = detect_stacks(tmp_path, include_infra=True)
    assert {"go_web", "nextjs", "infra_iac"} <= set(detected)

    poly = audit_polyglot_repository(tmp_path, include_infra=True)
    assert set(poly["detected_stacks"]) >= {"go_web", "nextjs", "infra_iac"}
    assert any(f["rule_id"] == "TDS-CUSTOM-GQL-001" for f in poly["custom_rule_findings"])

    # CLI polyglot audit + SARIF + HTML + polyglot test generation
    sarif_out = tmp_path / "poly.sarif.json"
    html_out = tmp_path / "poly.html"
    gen_dir = tmp_path / "gen_tests"

    rc_audit = tds_main(
        [
            "audit",
            str(tmp_path),
            "--stack",
            "auto",
            "--with-secrets",
            "--with-deps",
            "--sarif-out",
            str(sarif_out),
            "--html-out",
            str(html_out),
        ]
    )
    assert rc_audit == 0
    sarif_obj = json.loads(sarif_out.read_text(encoding="utf-8"))
    assert sarif_obj["version"] == "2.1.0"
    assert any(r["ruleId"] == "TDS-CUSTOM-GQL-001" for r in sarif_obj["runs"][0]["results"])
    assert html_out.exists()

    rc_gen = tds_main(["gen-tests", str(tmp_path), "--polyglot", "--out", str(gen_dir)])
    assert rc_gen == 0
    written_names = {p.name for p in gen_dir.iterdir()}
    assert "defensive_tds_test.go" in written_names
    assert "defensive_tds.next.spec.ts" in written_names


def test_all_seven_new_stack_test_generators_produce_valid_native_templates(tmp_path: Path):
    fixtures = [
        ("flask", "app.py", "from flask import Flask\n@app.route('/orders/<id>')\n@login_required\ndef o(id): pass\n", "test_generated_flask_tds.py", "SESSION_COOKIE_HTTPONLY"),
        ("nextjs", "app/api/orders/route.ts", "export async function GET() { const s = await auth(); return Response.json({}); }\n", "defensive_tds.next.spec.ts", "x-content-type-options"),
        ("go_web", "main.go", 'r.GET("/orders/:id", authMiddleware, h)\n', "defensive_tds_test.go", "httptest.NewRequest"),
        ("aspnet_core", "OrdersController.cs", '[Authorize]\n[HttpGet("api/orders/{id}")]\npublic IActionResult Get() => Ok();\n', "GeneratedDefensiveTdsTests.cs", "WebApplicationFactory<Program>"),
        ("rails", "config/routes.rb", 'get "/api/orders/:id", to: "orders#show"\n', "defensive_tds_spec.rb", "RSpec.describe"),
        ("laravel", "routes/api.php", "Route::get('/orders/{id}', 'OrderController@show')->middleware('auth');\n", "GeneratedDefensiveTdsTest.php", "GeneratedDefensiveTdsTest extends TestCase"),
        ("rust_web", "src/main.rs", 'let app = Router::new().route("/orders/:id", get(auth_user_handler));\n', "defensive_tds_test.rs", "#[tokio::test]"),
    ]
    for stack, rel, content, expected_fname, marker in fixtures:
        sub = tmp_path / stack
        fp = sub / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content, encoding="utf-8")
        st, fname, code = generate_multistack_tests(sub, stack=stack)
        assert st == stack
        assert fname == expected_fname
        assert marker in code


def test_runtime_http_verifier_live_non_fastapi_server_vulnerable_vs_hardened(tmp_path: Path):
    """Spin up a real stdlib TCP HTTP server (non-FastAPI) and verify vulnerable vs hardened modes."""
    state = {"hardened": False}

    class _DemoNonFastAPIHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, body: dict, extra_headers: dict[str, str] | None = None) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            if state["hardened"]:
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("X-Frame-Options", "DENY")
            for k, v in (extra_headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def do_OPTIONS(self) -> None:  # noqa: N802
            hdrs = {}
            if not state["hardened"]:
                origin = self.headers.get("Origin", "*")
                hdrs["Access-Control-Allow-Origin"] = origin
                hdrs["Access-Control-Allow-Credentials"] = "true"
            self._send_json(204, {}, hdrs)

        def do_GET(self) -> None:  # noqa: N802
            auth = self.headers.get("Authorization", "")
            if self.path == "/health":
                self._send_json(200, {"status": "ok"})
                return
            if self.path == "/api/me":
                if not state["hardened"]:
                    self._send_json(200, {"email": "u@example.com", "hashed_password": "secret"})
                elif auth == "Bearer valid-user-token":
                    self._send_json(200, {"email": "u@example.com"})
                else:
                    self._send_json(401, {"error": "unauthorized"})
                return
            if self.path == "/api/admin/metrics":
                if not state["hardened"]:
                    self._send_json(200, {"total": 10})
                elif auth == "Bearer valid-user-token":
                    self._send_json(403, {"error": "forbidden"})
                else:
                    self._send_json(401, {"error": "unauthorized"})
                return
            if self.path == "/api/orders/999":
                if not state["hardened"]:
                    self._send_json(200, {"order_id": 999})
                elif auth == "Bearer valid-user-token":
                    self._send_json(403, {"error": "not owner"})
                else:
                    self._send_json(401, {"error": "unauthorized"})
                return
            self._send_json(404, {"error": "not found"})

    server = ThreadingHTTPServer(("127.0.0.1", 0), _DemoNonFastAPIHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        base_url = f"http://127.0.0.1:{port}"
        openapi_spec = {
            "openapi": "3.1.0",
            "security": [{"bearerAuth": []}],
            "paths": {
                "/health": {"get": {"security": []}},
                "/api/me": {"get": {}},
                "/api/admin/metrics": {"get": {}},
            },
        }
        routes = load_routes_from_openapi(openapi_spec)
        assert any(r.tier == "admin_only" for r in routes)

        # 1. Vulnerable mode catches ALL 7 runtime HTTP checks
        vuln_rep = verify_http_service(
            base_url,
            routes,
            user_token="valid-user-token",
            other_owner_paths=["/api/orders/999"],
        )
        assert vuln_rep.passed is False
        vuln_ids = {f.rule_id for f in vuln_rep.findings}
        assert {
            "TDS-HTTP-001",
            "TDS-HTTP-002",
            "TDS-HTTP-003",
            "TDS-HTTP-004",
            "TDS-HTTP-005",
            "TDS-HTTP-006",
            "TDS-HTTP-007",
        } <= vuln_ids

        # 2. Hardened mode passes 100% cleanly + CLI `tds verify-http` exits 0 + exports SARIF
        state["hardened"] = True
        oa_file = tmp_path / "openapi.json"
        sarif_file = tmp_path / "http.sarif.json"
        oa_file.write_text(json.dumps(openapi_spec), encoding="utf-8")

        rc = tds_main(
            [
                "verify-http",
                "--",
                "--base-url",
                base_url,
                "--openapi",
                str(oa_file),
                "--user-token",
                "valid-user-token",
                "--other-owner-path",
                "/api/orders/999",
                "--sarif-out",
                str(sarif_file),
            ]
        )
        assert rc == 0
        assert sarif_file.exists()
        assert json.loads(sarif_file.read_text(encoding="utf-8"))["runs"][0]["results"] == []

        # 3. Safety guardrail refuses non-loopback host by default
        with pytest.raises(ValueError, match="non-loopback"):
            verify_http_service("https://example.com", [ContractRoute("GET", "/health", "public")])
    finally:
        server.shutdown()
        server.server_close()


def test_real_world_oss_regressions_maven_bom_nest_middleware_go_groups_and_secrets(tmp_path: Path):
    """Regression suite distilled from real OSS audits (Spring PetClinic, NestJS RealWorld, Go Gin RealWorld)."""
    # 1. Maven BOM-managed dependencies must NOT trigger TDS-DEP-001 false positives
    (tmp_path / "pom.xml").write_text(
        """<project>
          <parent>
            <groupId>org.springframework.boot</groupId>
            <artifactId>spring-boot-starter-parent</artifactId>
            <version>3.4.0</version>
          </parent>
          <dependencies>
            <dependency>
              <groupId>org.springframework.boot</groupId>
              <artifactId>spring-boot-starter-web</artifactId>
            </dependency>
          </dependencies>
        </project>""",
        encoding="utf-8",
    )
    dep_rep = audit_dependencies(tmp_path)
    assert not any(f.rule_id == "TDS-DEP-001" for f in dep_rep.findings)

    # 2. NestJS cross-file MiddlewareConsumer protects PUT /articles/:slug while catching unguarded DELETE /users/:slug
    from security.multistack_auditor import audit_express_nestjs_map

    nest_rep = audit_express_nestjs_map(
        {
            "src/article.module.ts": (
                "export class ArticleModule {\n"
                "  configure(consumer) {\n"
                "    consumer.apply(AuthMiddleware).forRoutes({path: 'articles/:slug', method: RequestMethod.PUT});\n"
                "  }\n"
                "}\n"
            ),
            "src/article.controller.ts": "@Controller('articles')\nclass C { @Put(':slug') upd() {} }\n",
            "src/user.controller.ts": "@Controller('users')\nclass U { @Delete(':slug') del() {} }\n",
        }
    )
    nest_flagged = [f.message for f in nest_rep.findings if f.rule_id == "TDS-JS-005"]
    assert not any("PUT /articles/:slug" in m for m in nest_flagged)
    assert any("DELETE /users/:slug" in m for m in nest_flagged)

    # 3. Go Gin group prefix + AuthMiddleware(false) vs AuthMiddleware(true)
    go_rep = audit_go_web_map(
        {
            "main.go": (
                'v1 := r.Group("/api")\n'
                'v1.Use(users.AuthMiddleware(false))\n'
                'articles.PublicReg(v1.Group("/articles"))\n'
                'v1.Use(users.AuthMiddleware(true))\n'
                'articles.PrivReg(v1.Group("/articles"))\n'
            ),
            "articles/routers.go": (
                'func PublicReg(router *gin.RouterGroup) { router.GET("/:slug", getOne) }\n'
                'func PrivReg(router *gin.RouterGroup) { router.DELETE("/:slug", delOne) }\n'
            ),
        }
    )
    route_auth = {(r.method, r.path): r.has_auth_guard for r in go_rep.routes}
    assert route_auth[("GET", "/api/articles/:slug")] is False
    assert route_auth[("DELETE", "/api/articles/:slug")] is True

    # 4. Secret guard scans .go files & multi-word hardcoded JWT passphrases
    from security.secret_guard import scan_text_for_secrets

    go_secret = scan_text_for_secrets('const JWTSecret = "A String Very Very Very Strong!!@##$!@#$"', "common/utils.go")
    assert any(f.rule_id == "TDS-SECRET-004" for f in go_secret)

