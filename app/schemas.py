"""Strict Pydantic request/response schemas preventing sensitive field leakage."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class UserPublic(BaseModel):
    """Public user representation intentionally omitting password_hash/salt/audit notes."""

    id: int
    username: str
    role: str


class OrderCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    item_name: str = Field(min_length=1, max_length=120)
    amount_cents: int = Field(ge=0, le=10_000_000)


class OrderPublic(BaseModel):
    """Public order representation intentionally omitting internal_audit_note."""

    id: int
    owner_id: int
    item_name: str
    amount_cents: int
    status: str


class AdminSummaryResponse(BaseModel):
    total_users: int
    total_orders: int
