"""Seed a cloned sandbox database with deterministic, non-PII synthetic test records."""

from __future__ import annotations

import argparse
import sqlite3
from contextlib import closing
from pathlib import Path

from app.auth import hash_password

SYNTHETIC_USERS = [
    ("alice_synth", "user", "AliceSynth!2026", "synthetic-audit-alice"),
    ("bob_synth", "user", "BobSynth!2026", "synthetic-audit-bob"),
    ("admin_synth", "admin", "AdminSynth!2026", "synthetic-audit-admin"),
]

SYNTHETIC_ORDERS = [
    ("alice_synth", "Notebook A5", 1200, "created", "synthetic-order-note-1"),
    ("alice_synth", "Mechanical Keyboard", 9500, "paid", "synthetic-order-note-2"),
    ("bob_synth", "USB-C Dock", 4800, "created", "synthetic-order-note-3"),
]


def seed_sandbox_db(sandbox_db: Path) -> dict[str, int]:
    """Populate synthetic users and orders into an empty cloned sandbox DB."""
    if not sandbox_db.exists():
        raise FileNotFoundError(f"Sandbox DB does not exist: {sandbox_db}")

    user_ids: dict[str, int] = {}
    with closing(sqlite3.connect(sandbox_db)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")

        for username, role, raw_password, audit_note in SYNTHETIC_USERS:
            pw_hash, pw_salt = hash_password(raw_password)
            cursor = conn.execute(
                """
                INSERT INTO users (username, role, password_hash, password_salt, internal_audit_note)
                VALUES (?, ?, ?, ?, ?)
                """,
                (username, role, pw_hash, pw_salt, audit_note),
            )
            user_ids[username] = int(cursor.lastrowid)

        for owner_name, item_name, amount_cents, status_val, audit_note in SYNTHETIC_ORDERS:
            conn.execute(
                """
                INSERT INTO orders (owner_id, item_name, amount_cents, status, internal_audit_note)
                VALUES (?, ?, ?, ?, ?)
                """,
                (user_ids[owner_name], item_name, amount_cents, status_val, audit_note),
            )

        conn.commit()

    return {
        "synthetic_users": len(SYNTHETIC_USERS),
        "synthetic_orders": len(SYNTHETIC_ORDERS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed synthetic non-PII data into a sandbox DB.")
    parser.add_argument("--target", type=Path, required=True, help="Path to sandbox SQLite DB")
    args = parser.parse_args()

    stats = seed_sandbox_db(args.target)
    print(
        f"[seed_synthetic] Seeded {stats['synthetic_users']} synthetic users and "
        f"{stats['synthetic_orders']} synthetic orders into {args.target}"
    )


if __name__ == "__main__":
    main()
