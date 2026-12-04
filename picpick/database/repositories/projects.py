from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from picpick.database.connection import create_connection


@dataclass(slots=True)
class ProjectRecord:
    id: str
    name: str
    root_path: str
    cache_path: str
    created_at: str
    updated_at: str
    settings_json: dict[str, Any] | str
    schema_version: int
    status: str = "active"

    def to_row(self) -> tuple[Any, ...]:
        return (
            self.id,
            self.name,
            self.root_path,
            self.cache_path,
            self.created_at,
            self.updated_at,
            json.dumps(self.settings_json) if isinstance(self.settings_json, dict) else str(self.settings_json),
            self.schema_version,
            self.status,
        )


class ProjectRepository:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)

    def _connect(self):
        return create_connection(self.db_path)

    def upsert(self, record: ProjectRecord) -> ProjectRecord:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        record = ProjectRecord(
            id=record.id,
            name=record.name,
            root_path=record.root_path,
            cache_path=record.cache_path,
            created_at=record.created_at or now,
            updated_at=record.updated_at or now,
            settings_json=record.settings_json,
            schema_version=record.schema_version,
            status=record.status,
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO projects(id, name, root_path, cache_path, created_at, updated_at, settings_json, schema_version, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name=excluded.name,
                    root_path=excluded.root_path,
                    cache_path=excluded.cache_path,
                    updated_at=excluded.updated_at,
                    settings_json=excluded.settings_json,
                    schema_version=excluded.schema_version,
                    status=excluded.status
                """,
                record.to_row(),
            )
            conn.commit()
        return record

    def get(self, project_id: str) -> ProjectRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, name, root_path, cache_path, created_at, updated_at, settings_json, schema_version, status FROM projects WHERE id=?",
                (project_id,),
            ).fetchone()
        if row is None:
            return None
        return ProjectRecord(**self._row_to_mapping(row))

    def list_by_state(self, state: str | None = None) -> list[ProjectRecord]:
        query = "SELECT id, name, root_path, cache_path, created_at, updated_at, settings_json, schema_version, status FROM projects"
        params: tuple[Any, ...] = ()
        if state is not None:
            query += " WHERE status = ?"
            params = (state,)
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [ProjectRecord(**self._row_to_mapping(row)) for row in rows]

    @staticmethod
    def _row_to_mapping(row: Any) -> dict[str, Any]:
        settings = row["settings_json"]
        if isinstance(settings, str):
            try:
                settings = json.loads(settings)
            except json.JSONDecodeError:
                settings = {"raw": settings}
        return {
            "id": row["id"],
            "name": row["name"],
            "root_path": row["root_path"],
            "cache_path": row["cache_path"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "settings_json": settings,
            "schema_version": row["schema_version"],
            "status": row["status"],
        }


__all__ = ["ProjectRecord", "ProjectRepository"]
