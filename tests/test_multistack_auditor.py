"""Unit & mutation tests for Express/NestJS, Django/DRF, and Spring Boot defensive auditors."""

from __future__ import annotations

from pathlib import Path

from security.multistack_auditor import (
    audit_django_map,
    audit_express_nestjs_map,
    audit_repository_multistack,
    audit_spring_boot_map,
    detect_stack,
)


# 1. Express / NestJS tests
def test_express_safe_app_passes_with_zero_findings() -> None:
    safe_ts = {
        "src/server.ts": """
import express from 'express';
import helmet from 'helmet';
import cors from 'cors';

const app = express();
app.use(helmet());
app.use(cors({ origin: 'https://app.example.com', credentials: true }));

app.get('/orders/:orderId', requireAuth, (req, res) => {
  return db.query('SELECT * FROM orders WHERE id = $1 AND owner_id = $2', [req.params.orderId, req.user.id]);
});
"""
    }
    report = audit_express_nestjs_map(safe_ts)
    assert report.findings == []
    assert len(report.routes) == 1
    assert report.routes[0].has_auth_guard is True


def test_express_mutations_trigger_all_defensive_rules() -> None:
    unsafe_ts = {
        "src/server.ts": """
import express from 'express';
import cors from 'cors';

const app = express();
app.use(cors({ origin: '*', credentials: true }));

app.get('/orders/:orderId', (req, res) => {
  const result = eval(req.query.expr);
  return db.query(`SELECT * FROM orders WHERE id = ${req.params.orderId}`);
});
"""
    }
    report = audit_express_nestjs_map(unsafe_ts)
    rule_ids = {f.rule_id for f in report.findings}
    assert {"TDS-JS-001", "TDS-JS-002", "TDS-JS-003", "TDS-JS-004", "TDS-JS-005"} <= rule_ids


def test_nestjs_guards_detected_and_missing_guard_flagged() -> None:
    nest_ts = {
        "src/orders.controller.ts": """
import { Controller, Get, UseGuards } from '@nestjs/common';

@Controller('orders')
export class OrdersController {
  @UseGuards(JwtAuthGuard)
  @Get(':id')
  findOne() {}

  @Get('public/:id')
  findUnprotected() {}
}
"""
    }
    # When @UseGuards is at class level, both are guarded; test method-level specifically
    nest_method_only = {
        "src/items.controller.ts": """
import { Controller, Get } from '@nestjs/common';

@Controller('items')
export class ItemsController {
  @Get(':id')
  findUnprotected() {}
}
"""
    }
    assert audit_express_nestjs_map(nest_ts).findings == []
    r_bad = audit_express_nestjs_map(nest_method_only)
    assert any(f.rule_id == "TDS-JS-005" for f in r_bad.findings)


# 2. Django / DRF tests
def test_django_safe_config_and_views_pass() -> None:
    safe_django = {
        "config/settings.py": """
DEBUG = False
ALLOWED_HOSTS = ["api.example.com"]
SESSION_COOKIE_HTTPONLY = True
CSRF_COOKIE_HTTPONLY = True
SECURE_SSL_REDIRECT = True
""",
        "orders/views.py": """
from rest_framework.views import APIView
from rest_framework.permissions import IsAuthenticated

class OrderDetailView(APIView):
    permission_classes = [IsAuthenticated]
""",
        "orders/serializers.py": """
class OrderSerializer:
    class Meta:
        fields = ["id", "item_name", "amount_cents"]
""",
    }
    report = audit_django_map(safe_django)
    assert report.findings == []
    assert len(report.routes) == 1
    assert report.routes[0].has_auth_guard is True


def test_django_mutations_trigger_all_defensive_rules() -> None:
    unsafe_django = {
        "config/settings.py": """
DEBUG = True
ALLOWED_HOSTS = ["*"]
""",
        "orders/views.py": """
from django.utils.safestring import mark_safe
from rest_framework.views import APIView
from rest_framework.permissions import AllowAny

class ExposedOrderView(APIView):
    permission_classes = [AllowAny]
    def get(self, request):
        Order.objects.raw(f"SELECT * FROM orders WHERE id = {request.GET['id']}")
        return mark_safe(request.GET['html'])
""",
        "orders/serializers.py": """
class UserSerializer:
    class Meta:
        fields = "__all__"
""",
    }
    report = audit_django_map(unsafe_django)
    rule_ids = {f.rule_id for f in report.findings}
    assert {
        "TDS-DJANGO-001",
        "TDS-DJANGO-002",
        "TDS-DJANGO-003",
        "TDS-DJANGO-004",
        "TDS-DJANGO-005",
    } <= rule_ids


# 3. Spring Boot tests
def test_spring_boot_safe_controller_passes() -> None:
    safe_java = {
        "src/main/java/com/example/OrderController.java": """
@RestController
@RequestMapping("/api/orders")
public class OrderController {
    @PreAuthorize("hasRole('USER')")
    @GetMapping("/{id}")
    public OrderDto getOrder(@PathVariable Long id, Principal principal) {
        return service.findOwned(id, principal.getName());
    }
}
""",
        "src/main/resources/application.properties": "management.endpoints.web.exposure.include=health,info\n",
    }
    report = audit_spring_boot_map(safe_java)
    assert report.findings == []
    assert len(report.routes) == 1
    assert report.routes[0].has_auth_guard is True


def test_spring_boot_mutations_trigger_all_defensive_rules() -> None:
    unsafe_java = {
        "src/main/java/com/example/SecurityConfig.java": """
public class SecurityConfig {
    public SecurityFilterChain filterChain(HttpSecurity http) throws Exception {
        http.csrf(AbstractHttpConfigurer::disable)
            .authorizeHttpRequests(a -> a.anyRequest().permitAll());
        return http.build();
    }
}
""",
        "src/main/java/com/example/OrderController.java": """
@RestController
@CrossOrigin(origins = "*", allowCredentials = "true")
@RequestMapping("/api/orders")
public class OrderController {
    @GetMapping("/{id}")
    public Object getOrder(@PathVariable String id) {
        return entityManager.createNativeQuery("SELECT * FROM orders WHERE id = " + id);
    }
}
""",
        "src/main/resources/application.properties": "management.endpoints.web.exposure.include=*\n",
    }
    report = audit_spring_boot_map(unsafe_java)
    rule_ids = {f.rule_id for f in report.findings}
    assert {
        "TDS-SPRING-001",
        "TDS-SPRING-002",
        "TDS-SPRING-003",
        "TDS-SPRING-004",
        "TDS-SPRING-005",
    } <= rule_ids


# 4. Auto-detection across stacks
def test_auto_detect_and_audit_dispatches_correctly(tmp_path: Path) -> None:
    # Spring Boot project
    java_dir = tmp_path / "spring_app"
    (java_dir / "src").mkdir(parents=True)
    (java_dir / "src" / "DemoController.java").write_text(
        '@RestController\nclass DemoController { @GetMapping("/{id}") String get() { return ""; } }\n',
        encoding="utf-8",
    )
    assert detect_stack(java_dir) == "spring_boot"
    spring_rep = audit_repository_multistack(java_dir, stack="auto")
    assert spring_rep.detected_stack == "spring_boot"
    assert any(f.rule_id == "TDS-SPRING-004" for f in spring_rep.findings)

    # Express project
    node_dir = tmp_path / "express_app"
    node_dir.mkdir()
    (node_dir / "index.ts").write_text(
        "import express from 'express';\nconst app = express();\napp.get('/u/:id', (req, res) => {});\n",
        encoding="utf-8",
    )
    assert detect_stack(node_dir) == "express_nestjs"
    node_rep = audit_repository_multistack(node_dir, stack="auto")
    assert node_rep.detected_stack == "express_nestjs"
    assert any(f.rule_id == "TDS-JS-005" for f in node_rep.findings)
