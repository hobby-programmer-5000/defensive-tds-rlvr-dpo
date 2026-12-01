"""Deterministically clone ONLY database schema (0 real rows) into an isolated sandbox DB."""

from __future__ import annotations

import argparse
import sqlite3
from contextlib import closing
from pathlib import Path


def extract_schema_ddl(source_db: Path) -> list[str]:
    """Read table, index, trigger, and view DDL statements from a SQLite database."""
    if not source_db.exists():
        raise FileNotFoundError(f"Source database does not exist: {source_db}")

    statements: list[str] = []
    with closing(sqlite3.connect(f"file:{source_db}?mode=ro", uri=True)) as conn:
        rows = conn.execute(
            """
            SELECT type, name, sql
            FROM sqlite_master
            WHERE sql IS NOT NULL
              AND name NOT LIKE 'sqlite_%'
            ORDER BY
              CASE type
                WHEN 'table' THEN 1
                WHEN 'index' THEN 2
                WHEN 'trigger' THEN 3
                WHEN 'view' THEN 4
                ELSE 5
              END,
              name ASC
            """
        ).fetchall()
        for _obj_type, _name, sql in rows:
            cleaned = sql.strip()
            if not cleaned.endswith(";"):
                cleaned += ";"
            statements.append(cleaned)
    return statements


def clone_schema_only(source_db: Path, sandbox_db: Path, overwrite: bool = True) -> dict[str, int]:
    """Create a fresh sandbox DB with identical schema and zero copied data rows."""
    statements = extract_schema_ddl(source_db)
    sandbox_db.parent.mkdir(parents=True, exist_ok=True)
    if sandbox_db.exists():
        if not overwrite:
            raise FileExistsError(f"Sandbox database already exists: {sandbox_db}")
        sandbox_db.unlink()

    with closing(sqlite3.connect(sandbox_db)) as dest_conn:
        dest_conn.execute("PRAGMA foreign_keys = ON;")
        for stmt in statements:
            dest_conn.execute(stmt)
        dest_conn.commit()

        tables = [
            row[0]
            for row in dest_conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        ]
        total_rows = 0
        for table in tables:
            quoted_table = '"' + table.replace('"', '""') + '"'
            # Table identifier comes strictly from sqlite_master metadata, not user input.
            total_rows += dest_conn.execute(f"SELECT COUNT(*) FROM {quoted_table}").fetchone()[0]  # tds-guard: ignore

    return {
        "ddl_statements": len(statements),
        "tables_cloned": len(tables),
        "rows_copied": total_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Clone SQLite schema only into a sandbox DB.")
    parser.add_argument("--source", type=Path, required=True, help="Path to source SQLite DB")
    parser.add_argument("--target", type=Path, required=True, help="Path to target sandbox DB")
    args = parser.parse_args()

    stats = clone_schema_only(args.source, args.target)
    print(
        f"[clone_schema] Cloned {stats['tables_cloned']} tables "
        f"({stats['ddl_statements']} DDL statements, {stats['rows_copied']} rows copied) -> {args.target}"
    )


if __name__ == "__main__":
    main()
