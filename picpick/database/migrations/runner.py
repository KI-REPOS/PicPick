from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from picpick.database.connection import create_connection

DEFAULT_MIGRATIONS_DIR = Path(__file__).resolve().parent


def _migration_version(path: Path) -> int:
    stem = path.stem
    prefix = stem.split("_", 1)[0]
    try:
        return int(prefix)
    except ValueError as exc:  # pragma: no cover - invalid file names are rejected early.
        raise ValueError(f"Invalid migration filename: {path.name}") from exc


def list_migration_files(migrations_dir: str | Path | None = None) -> list[Path]:
    directory = Path(migrations_dir) if migrations_dir is not None else DEFAULT_MIGRATIONS_DIR
    return sorted(
        (path for path in directory.glob("*.sql") if path.is_file()),
        key=lambda path: _migration_version(path),
    )


def _execute_migration(conn: sqlite3.Connection, sql: str) -> None:
    statement_lines: list[str] = []
    for line in sql.splitlines(keepends=True):
        statement_lines.append(line)
        statement = "".join(statement_lines)
        if sqlite3.complete_statement(statement):
            if statement.strip():
                conn.execute(statement)
            statement_lines.clear()

    trailing = "".join(statement_lines)
    if any(
        line.strip() and not line.lstrip().startswith("--")
        for line in trailing.splitlines()
    ):
        raise sqlite3.OperationalError("Incomplete SQL statement in migration")


def get_db_schema_version(db_path: str | Path) -> int:
    db_file = Path(db_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)

    with create_connection(db_file) as conn:
        table_exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='schema_migrations'"
        ).fetchone()
        if table_exists is None:
            return 0
        row = conn.execute("SELECT MAX(version) FROM schema_migrations").fetchone()
        return int(row[0] or 0)


def run_migrations(db_path: str | Path, migrations_dir: str | Path | None = None) -> int:
    db_file = Path(db_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)
    migration_files = list_migration_files(migrations_dir)
    if not migration_files:
        raise FileNotFoundError(f"No SQL migrations found in {DEFAULT_MIGRATIONS_DIR}")

    current_version = get_db_schema_version(db_file)
    latest_code_version = max(_migration_version(path) for path in migration_files)
    if current_version > latest_code_version:
        raise RuntimeError(
            f"Database schema version {current_version} is newer than the code's latest migration {latest_code_version}."
        )

    applied = 0
    for migration_path in migration_files:
        version = _migration_version(migration_path)
        if version <= current_version:
            continue

        sql = migration_path.read_text(encoding="utf-8")
        with create_connection(db_file) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                _execute_migration(conn, sql)
                conn.execute(
                    "INSERT INTO schema_migrations(version, applied_at, description) VALUES (?, ?, ?)",
                    (
                        version,
                        datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        migration_path.stem,
                    ),
                )
                conn.commit()
            except Exception:
                conn.rollback()
                raise
        current_version = version
        applied += 1

    return applied


__all__ = ["get_db_schema_version", "list_migration_files", "run_migrations"]
