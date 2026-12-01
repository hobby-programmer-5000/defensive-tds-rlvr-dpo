"""Unit tests for the PostgreSQL schema-only clone guardrails."""

from __future__ import annotations

from pathlib import Path

import pytest

from sandbox.postgres_clone import (
    build_pg_dump_schema_command,
    build_psql_restore_command,
    clone_postgres_schema_only,
    sanitize_dsn_for_log,
    validate_schema_only_sql,
)


def test_sanitize_dsn_masks_password() -> None:
    masked = sanitize_dsn_for_log("postgresql://prod_user:SuperSecret123@db.internal:5432/appdb")
    assert "SuperSecret123" not in masked
    assert masked == "postgresql://prod_user:***@db.internal:5432/appdb"


def test_pg_dump_command_enforces_schema_only_flags(tmp_path: Path) -> None:
    out_sql = tmp_path / "schema.sql"
    argv = build_pg_dump_schema_command("postgresql://u:p@host:5432/db", out_sql)
    assert argv[0] == "pg_dump"
    assert "--schema-only" in argv
    assert "--no-owner" in argv
    assert "--no-privileges" in argv


def test_psql_restore_command_is_atomic(tmp_path: Path) -> None:
    out_sql = tmp_path / "schema.sql"
    argv = build_psql_restore_command("postgresql://u:p@sandbox:5432/db", out_sql)
    assert "--single-transaction" in argv
    assert "ON_ERROR_STOP=1" in argv


def test_validate_schema_only_sql_allows_clean_ddl() -> None:
    clean_ddl = """
    CREATE TABLE public.users (id uuid PRIMARY KEY, email text NOT NULL);
    CREATE INDEX idx_users_email ON public.users (email);
    """
    validate_schema_only_sql(clean_ddl)


def test_validate_schema_only_sql_blocks_data_rows() -> None:
    with pytest.raises(ValueError, match="non-schema data statement"):
        validate_schema_only_sql("COPY public.users (id, email) FROM stdin;\n1\treal@corp.com\n\\.\n")

    with pytest.raises(ValueError, match="non-schema data statement"):
        validate_schema_only_sql("INSERT INTO public.users VALUES ('1', 'real@corp.com');")


def test_dry_run_masks_credentials(tmp_path: Path) -> None:
    res = clone_postgres_schema_only(
        source_dsn="postgresql://src:TopSecret@prod:5432/app",
        sandbox_dsn="postgresql://sbx:SbxSecret@localhost:5432/sandbox",
        schema_sql_out=tmp_path / "schema.sql",
        dry_run=True,
    )
    assert res["mode"] == "dry_run"
    assert "TopSecret" not in str(res["source"])
    assert "SbxSecret" not in str(res["sandbox"])
