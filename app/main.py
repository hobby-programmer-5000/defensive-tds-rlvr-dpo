"""Sample FastAPI service demonstrating defensive security invariants for TDS."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response, status

from app.auth import TokenClaims, create_access_token, verify_access_token, verify_password
from app.db import get_connection, init_schema
from app.schemas import (
    AdminSummaryResponse,
    LoginRequest,
    OrderCreateRequest,
    OrderPublic,
    TokenResponse,
    UserPublic,
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_schema()
    yield


app = FastAPI(
    title="Defensive TDS Sample API",
    version="0.1.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next) -> Response:
    """Attach baseline defensive HTTP security headers to every response."""
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Content-Security-Policy"] = "default-src 'none'; frame-ancestors 'none'"
    response.headers["Cache-Control"] = "no-store"
    return response


def get_current_user(authorization: str | None = Header(default=None)) -> TokenClaims:
    """Authenticate Bearer token on protected routes."""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or malformed Authorization header",
        )
    token = authorization.removeprefix("Bearer ").strip()
    claims = verify_access_token(token)
    if claims is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired access token",
        )
    return claims


def require_admin(current_user: TokenClaims = Depends(get_current_user)) -> TokenClaims:
    """Enforce explicit admin role authorization."""
    if current_user.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Administrator role required",
        )
    return current_user


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/auth/login", response_model=TokenResponse)
def login(payload: LoginRequest) -> TokenResponse:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT id, username, role, password_hash, password_salt FROM users WHERE username = ?",
            (payload.username,),
        ).fetchone()

    if row is None or not verify_password(
        payload.password, row["password_hash"], row["password_salt"]
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid credentials",
        )

    token = create_access_token(
        user_id=row["id"],
        username=row["username"],
        role=row["role"],
    )
    return TokenResponse(access_token=token)


@app.get("/users/me", response_model=UserPublic)
def read_me(current_user: TokenClaims = Depends(get_current_user)) -> UserPublic:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT id, username, role FROM users WHERE id = ?",
            (current_user.user_id,),
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")
    return UserPublic(id=row["id"], username=row["username"], role=row["role"])


@app.get("/orders", response_model=list[OrderPublic])
def list_my_orders(
    q: str | None = Query(default=None, max_length=100),
    current_user: TokenClaims = Depends(get_current_user),
) -> list[OrderPublic]:
    """List orders strictly scoped to the authenticated owner using parameterized SQL."""
    with get_connection() as conn:
        if q:
            rows = conn.execute(
                """
                SELECT id, owner_id, item_name, amount_cents, status
                FROM orders
                WHERE owner_id = ? AND item_name LIKE ? ESCAPE '\\'
                ORDER BY id ASC
                """,
                (current_user.user_id, f"%{_escape_like(q)}%"),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, owner_id, item_name, amount_cents, status
                FROM orders
                WHERE owner_id = ?
                ORDER BY id ASC
                """,
                (current_user.user_id,),
            ).fetchall()
    return [OrderPublic(**dict(row)) for row in rows]


@app.post("/orders", response_model=OrderPublic, status_code=status.HTTP_201_CREATED)
def create_order(
    payload: OrderCreateRequest,
    current_user: TokenClaims = Depends(get_current_user),
) -> OrderPublic:
    """Create an order owned by the authenticated caller."""
    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO orders (owner_id, item_name, amount_cents, status, internal_audit_note)
            VALUES (?, ?, ?, 'created', ?)
            """,
            (current_user.user_id, payload.item_name, payload.amount_cents, "auto-recorded"),
        )
        conn.commit()
        order_id = cursor.lastrowid
        row = conn.execute(
            "SELECT id, owner_id, item_name, amount_cents, status FROM orders WHERE id = ?",
            (order_id,),
        ).fetchone()
    return OrderPublic(**dict(row))


@app.get("/orders/{order_id}", response_model=OrderPublic)
def get_order(
    order_id: int,
    current_user: TokenClaims = Depends(get_current_user),
) -> OrderPublic:
    """Fetch a single order enforcing strict owner-or-admin access control."""
    with get_connection() as conn:
        row = conn.execute(
            "SELECT id, owner_id, item_name, amount_cents, status FROM orders WHERE id = ?",
            (order_id,),
        ).fetchone()

    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Order not found")

    if row["owner_id"] != current_user.user_id and current_user.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied for this resource",
        )
    return OrderPublic(**dict(row))


@app.get("/admin/summary", response_model=AdminSummaryResponse)
def admin_summary(_admin: TokenClaims = Depends(require_admin)) -> AdminSummaryResponse:
    """Admin-only aggregate metrics endpoint."""
    with get_connection() as conn:
        user_count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        order_count = conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
    return AdminSummaryResponse(total_users=user_count, total_orders=order_count)


def _escape_like(term: str) -> str:
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
