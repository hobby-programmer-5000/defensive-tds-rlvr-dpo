"""Defensive authentication utilities: PBKDF2 password hashing and HMAC-SHA256 tokens."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from dataclasses import dataclass

PBKDF2_ITERATIONS = 120_000


def _get_signing_secret() -> bytes:
    """Read token signing secret from environment (ephemeral dev fallback only)."""
    secret = os.getenv("TDS_TOKEN_SECRET", "dev-sandbox-only-change-in-prod-secret")
    return secret.encode("utf-8")


def hash_password(password: str, salt_hex: str | None = None) -> tuple[str, str]:
    """Hash a password with PBKDF2-HMAC-SHA256 and a random per-user salt."""
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    derived = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS
    )
    return derived.hex(), salt.hex()


def verify_password(password: str, expected_hash_hex: str, salt_hex: str) -> bool:
    """Verify a password in constant time."""
    actual_hash_hex, _ = hash_password(password, salt_hex=salt_hex)
    return hmac.compare_digest(actual_hash_hex, expected_hash_hex)


@dataclass(frozen=True)
class TokenClaims:
    user_id: int
    username: str
    role: str
    exp: int


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(encoded: str) -> bytes:
    padding = "=" * ((4 - len(encoded) % 4) % 4)
    return base64.urlsafe_b64decode(encoded + padding)


def create_access_token(
    user_id: int,
    username: str,
    role: str,
    ttl_seconds: int = 1800,
) -> str:
    """Issue an HMAC-SHA256 signed bearer token with explicit expiration."""
    payload = {
        "sub": user_id,
        "username": username,
        "role": role,
        "exp": int(time.time()) + ttl_seconds,
    }
    payload_bytes = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    payload_b64 = _b64url_encode(payload_bytes)
    signature = hmac.new(_get_signing_secret(), payload_b64.encode("ascii"), hashlib.sha256).digest()
    return f"{payload_b64}.{_b64url_encode(signature)}"


def verify_access_token(token: str) -> TokenClaims | None:
    """Validate token structure, constant-time HMAC signature, and expiration."""
    if not token or token.count(".") != 1:
        return None
    payload_b64, sig_b64 = token.split(".", 1)
    if not payload_b64 or not sig_b64:
        return None

    expected_sig = hmac.new(
        _get_signing_secret(), payload_b64.encode("ascii"), hashlib.sha256
    ).digest()
    expected_sig_b64 = _b64url_encode(expected_sig)
    if not hmac.compare_digest(sig_b64, expected_sig_b64):
        return None

    try:
        data = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        exp = int(data["exp"])
        if exp <= int(time.time()):
            return None
        return TokenClaims(
            user_id=int(data["sub"]),
            username=str(data["username"]),
            role=str(data["role"]),
            exp=exp,
        )
    except (ValueError, KeyError, TypeError):
        return None
