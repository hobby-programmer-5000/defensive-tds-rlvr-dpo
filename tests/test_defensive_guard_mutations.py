"""Defensive Guardrail Mutation Self-Tests.

Proves that if a developer accidentally drops an ownership check, leaks an ORM model,
adds a privileged field to a self-service DTO, widens CORS, or forgets Jinja2 autoescape,
our static defensive engine catches and blocks it immediately before runtime.
"""

from __future__ import annotations

from security.fastapi_auditor import audit_source_map
from security.static_guard import scan_source


def test_mutation_missing_ownership_check_triggers_tds_fastapi_005() -> None:
    mutated_route = """
from fastapi import APIRouter, Depends

router = APIRouter(prefix="/orders")

@router.get("/{order_id}")
def read_order(order_id: int, current_user = Depends(get_current_user)):
    # Developer accidentally removed `if order.owner_id != current_user.id: raise 403`
    return db_fetch(order_id)
"""
    report = audit_source_map({"routes/orders.py": mutated_route})
    rule_ids = {f.rule_id for f in report.policy_findings}
    assert "TDS-FASTAPI-005" in rule_ids


def test_safe_ownership_check_is_classified_as_owner_scoped_without_005() -> None:
    safe_route = """
from fastapi import APIRouter, Depends, HTTPException

router = APIRouter(prefix="/orders")

@router.get("/{order_id}")
def read_order(order_id: int, current_user = Depends(get_current_user)):
    order = db_fetch(order_id)
    if order.owner_id != current_user.id:
        raise HTTPException(status_code=403)
    return order
"""
    report = audit_source_map({"routes/orders.py": safe_route})
    rule_ids = {f.rule_id for f in report.policy_findings}
    assert "TDS-FASTAPI-005" not in rule_ids
    assert report.routes[0].access_tier == "owner_scoped"


def test_mutation_exposing_sensitive_orm_table_triggers_tds_fastapi_004() -> None:
    mutated_app = {
        "models.py": """
from sqlmodel import SQLModel

class User(SQLModel, table=True):
    id: int
    email: str
    hashed_password: str
""",
        "routes/users.py": """
from fastapi import APIRouter, Depends
from models import User

router = APIRouter(prefix="/users")

@router.get("/me", response_model=User)
def get_me(current_user = Depends(get_current_user)):
    return current_user
""",
    }
    report = audit_source_map(mutated_app)
    assert any(f.rule_id == "TDS-FASTAPI-004" and f.severity == "HIGH" for f in report.policy_findings)


def test_mutation_privileged_field_in_self_service_schema_triggers_tds_fastapi_006() -> None:
    mutated_schema = """
from pydantic import BaseModel

class UserUpdateMe(BaseModel):
    full_name: str | None = None
    is_superuser: bool = False
"""
    report = audit_source_map({"schemas.py": mutated_schema})
    assert any(f.rule_id == "TDS-FASTAPI-006" and f.severity == "HIGH" for f in report.policy_findings)


def test_mutation_cors_wildcard_with_credentials_triggers_high_001() -> None:
    mutated_main = """
from fastapi import FastAPI
from starlette.middleware.cors import CORSMiddleware

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
)
"""
    report = audit_source_map({"main.py": mutated_main})
    assert any(f.rule_id == "TDS-FASTAPI-001" and f.severity == "HIGH" for f in report.policy_findings)


def test_mutation_four_tier_classification_accuracy() -> None:
    sample = {
        "main.py": """
from fastapi import APIRouter, Depends, HTTPException

router = APIRouter()

@router.get("/health")
def health():
    return {"ok": True}

@router.get("/users/me")
def me(current_user = Depends(get_current_user)):
    return current_user

@router.get("/items/{item_id}")
def get_item(item_id: int, current_user = Depends(get_current_user)):
    item = fetch(item_id)
    if item.owner_id != current_user.id:
        raise HTTPException(status_code=403)
    return item

@router.get("/admin/metrics", dependencies=[Depends(require_admin)])
def metrics():
    return {"count": 1}
"""
    }
    report = audit_source_map(sample)
    tier_by_handler = {r.handler: r.access_tier for r in report.routes}
    assert tier_by_handler == {
        "health": "public",
        "me": "authenticated",
        "get_item": "owner_scoped",
        "metrics": "admin_only",
    }


def test_mutation_jinja2_without_autoescape_still_blocked() -> None:
    code = "from jinja2 import Template\nhtml = Template('<p>{{ user }}</p>').render(user='a')\n"
    findings = scan_source(code, "mailer.py")
    assert any(f.rule_id == "TDS-SAST-005" and f.severity == "HIGH" for f in findings)
