"""Defensive tests guaranteeing zero production row leakage during sandbox schema cloning."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

from app.auth import hash_password
from app.db import init_schema
from sandbox.clone_schema import clone_schema_only
from sandbox.seed_synthetic import seed_sandbox_db


def test_clone_schema_copies_structure_without_any_source_rows(tmp_path: Path) -> None:
    source_db = tmp_path / "prod_like_source.db"
    sandbox_db = tmp_path / "isolated_sandbox.db"

    init_schema(source_db)
    pw_hash, pw_salt = hash_password("RealProdSecret#999")
    with closing(sqlite3.connect(source_db)) as conn:
        conn.execute(
            """
            INSERT INTO users (username, role, password_hash, password_salt, internal_audit_note)
            VALUES (?, ?, ?, ?, ?)
            """,
            ("real_prod_customer", "user", pw_hash, pw_salt, "CONFIDENTIAL_PROD_NOTE"),
        )
        conn.commit()

    stats = clone_schema_only(source_db, sandbox_db)
    assert stats["tables_cloned"] == 2
    assert stats["rows_copied"] == 0

    with closing(sqlite3.connect(sandbox_db)) as conn:
        users_count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        orders_count = conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
        assert users_count == 0
        assert orders_count == 0


def test_seed_synthetic_populates_only_synthetic_records(tmp_path: Path) -> None:
    source_db = tmp_path / "source.db"
    sandbox_db = tmp_path / "sandbox.db"

    init_schema(source_db)
    clone_schema_only(source_db, sandbox_db)
    stats = seed_sandbox_db(sandbox_db)

    assert stats["synthetic_users"] == 3
    assert stats["synthetic_orders"] == 3

    with closing(sqlite3.connect(sandbox_db)) as conn:
        usernames = [r[0] for r in conn.execute("SELECT username FROM users").fetchall()]
        assert all(name.endswith("_synth") for name in usernames)
