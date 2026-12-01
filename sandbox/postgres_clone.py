"""PostgreSQL schema-only cloning adapter with strict zero-row data leakage guards.

Uses `pg_dump --schema-only --no-owner --no-privileges` (via explicit argv, never shell=True)
and validates that the extracted DDL contains zero COPY/INSERT data statements before restoring
into an isolated sandbox PostgreSQL container.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

DATA_STATEMENT_RE = re.compile(
    r"^\s*(COPY\s+.+\s+FROM\s+stdin|INSERT\s+INTO\s+)",
    re.IGNORECASE | re.MULTILINE,
)


def sanitize_dsn_for_log(dsn: str) -> str:
    """Mask password inside a PostgreSQL DSN before printing logs."""
    parsed = urlsplit(dsn)
    if parsed.password is None:
        return dsn
    host_part = parsed.hostname or ""
    if parsed.port:
        host_part = f"{host_part}:{parsed.port}"
    user_part = parsed.username or ""
    netloc = f"{user_part}:***@{host_part}" if user_part else f"***@{host_part}"
    return urlunsplit((parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment))


def validate_schema_only_sql(ddl_text: str) -> None:
    """Fail closed if a schema dump unexpectedly contains data rows (COPY/INSERT)."""
    match = DATA_STATEMENT_RE.search(ddl_text)
    if match:
        raise ValueError(
            f"Refusing to restore non-schema data statement detected in dump: {match.group(0).strip()!r}"
        )


def build_pg_dump_schema_command(source_dsn: str, output_sql: Path) -> list[str]:
    """Build explicit argv list for schema-only pg_dump (zero real rows)."""
    return [
        "pg_dump",
        "--schema-only",
        "--no-owner",
        "--no-privileges",
        "--no-comments",
        "--file",
        str(output_sql),
        source_dsn,
    ]


def build_psql_restore_command(sandbox_dsn: str, schema_sql: Path) -> list[str]:
    """Build explicit argv list for atomic transactional DDL restore via psql."""
    return [
        "psql",
        "--set",
        "ON_ERROR_STOP=1",
        "--single-transaction",
        "--file",
        str(schema_sql),
        sandbox_dsn,
    ]


def clone_postgres_schema_only(
    source_dsn: str,
    sandbox_dsn: str,
    schema_sql_out: Path,
    dry_run: bool = False,
) -> dict[str, str | int]:
    """Extract schema-only DDL from source PostgreSQL and restore into sandbox PostgreSQL."""
    dump_cmd = build_pg_dump_schema_command(source_dsn, schema_sql_out)
    restore_cmd = build_psql_restore_command(sandbox_dsn, schema_sql_out)

    if dry_run:
        return {
            "mode": "dry_run",
            "source": sanitize_dsn_for_log(source_dsn),
            "sandbox": sanitize_dsn_for_log(sandbox_dsn),
            "schema_file": str(schema_sql_out),
            "dump_flags": " ".join(dump_cmd[1:-1]),
        }

    for binary in ("pg_dump", "psql"):
        if shutil.which(binary) is None:
            raise FileNotFoundError(
                f"Required PostgreSQL client tool '{binary}' not found on PATH. "
                "Run inside docker-compose.postgres-sandbox.yml or install PostgreSQL client tools."
            )

    schema_sql_out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(dump_cmd, check=True)

    ddl_text = schema_sql_out.read_text(encoding="utf-8")
    validate_schema_only_sql(ddl_text)

    subprocess.run(restore_cmd, check=True)
    return {
        "mode": "executed",
        "source": sanitize_dsn_for_log(source_dsn),
        "sandbox": sanitize_dsn_for_log(sandbox_dsn),
        "schema_bytes": len(ddl_text.encode("utf-8")),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Clone PostgreSQL schema only (0 rows) into sandbox DB.")
    parser.add_argument("--source-dsn", required=True, help="Source PostgreSQL connection URL")
    parser.add_argument("--sandbox-dsn", required=True, help="Target isolated sandbox PostgreSQL URL")
    parser.add_argument("--schema-out", type=Path, default=Path("data/cloned_schema.sql"))
    parser.add_argument("--dry-run", action="store_true", help="Print sanitized plan without running pg_dump")
    args = parser.parse_args()

    result = clone_postgres_schema_only(
        source_dsn=args.source_dsn,
        sandbox_dsn=args.sandbox_dsn,
        schema_sql_out=args.schema_out,
        dry_run=args.dry_run,
    )
    print(f"[postgres_clone] {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
