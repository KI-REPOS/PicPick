from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from picpick.database.connection import create_connection
from picpick.database.migrations.runner import run_migrations
from picpick.database.writer import get_writer


@dataclass(frozen=True)
class ProjectManifest:
    id: str
    root: Path
    cache_path: Path
    schema_version: int
    settings: dict[str, Any]
    name: str = "PicPick Project"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "root": str(self.root),
            "cache_path": str(self.cache_path),
            "schema_version": self.schema_version,
            "settings": self.settings,
            "name": self.name,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ProjectManifest":
        return cls(
            id=str(payload["id"]),
            root=Path(payload["root"]),
            cache_path=Path(payload["cache_path"]),
            schema_version=int(payload["schema_version"]),
            settings=dict(payload.get("settings", {})),
            name=str(payload.get("name", "PicPick Project")),
        )

    def validate(self) -> None:
        if not self.id:
            raise ValueError("Manifest id is required")
        if self.schema_version < 1:
            raise ValueError("schema_version must be >= 1")
        if not isinstance(self.settings, dict):
            raise ValueError("Manifest settings must be a dictionary")
        if not self.name.strip():
            raise ValueError("Project name is required")


def _manifest_path(root: Path) -> Path:
    return root / "picpick.project.json"


def create_project_manifest(
    root: str | Path,
    *,
    settings: dict[str, Any] | None = None,
    cache_path: str | Path | None = None,
    schema_version: int = 1,
    name: str = "PicPick Project",
) -> ProjectManifest:
    root_path = Path(root).expanduser().resolve()
    root_path.mkdir(parents=True, exist_ok=True)

    default_settings: dict[str, Any] = {}
    if settings is None:
        default_settings = {
            "face_detection_enabled": False,
            "face_quality_enabled": False,
            "face_identity_enabled": False,
        }
    default_settings["proxy_profile"] = "balanced"
    resolved_settings = {**default_settings, **(settings or {})}

    project_id = str(uuid.uuid4())
    resolved_cache = Path(cache_path).expanduser().resolve() if cache_path is not None else root_path / "_picpick"
    manifest = ProjectManifest(
        id=project_id,
        root=root_path,
        cache_path=resolved_cache,
        schema_version=schema_version,
        settings=resolved_settings,
        name=name.strip(),
    )
    manifest.validate()

    resolved_cache.mkdir(parents=True, exist_ok=True)
    db_path = resolved_cache / "picpick.db"
    run_migrations(db_path)

    with create_connection(db_path) as conn:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        row = conn.execute("SELECT COUNT(*) FROM projects").fetchone()
        project_count = int(row[0]) if row is not None else 0
        if project_count == 0:
            conn.execute(
                """
                INSERT INTO projects(id, name, root_path, cache_path, created_at, updated_at, settings_json, schema_version, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'active')
                """,
                (
                    manifest.id,
                    manifest.name,
                    str(manifest.root),
                    str(manifest.cache_path),
                    now,
                    now,
                    json.dumps(manifest.settings),
                    manifest.schema_version,
                ),
            )
        else:
            conn.execute(
                """
                UPDATE projects SET name=?, root_path=?, cache_path=?, updated_at=?, settings_json=?, schema_version=? WHERE id=?
                """,
                (
                    manifest.name,
                    str(manifest.root),
                    str(manifest.cache_path),
                    now,
                    json.dumps(manifest.settings),
                    manifest.schema_version,
                    manifest.id,
                ),
            )
        conn.commit()

    manifest_path = _manifest_path(root_path)
    manifest_path.write_text(json.dumps(manifest.to_dict(), indent=2), encoding="utf-8")
    return manifest


def open_project_manifest(root: str | Path) -> ProjectManifest:
    root_path = Path(root).expanduser().resolve()
    manifest_path = _manifest_path(root_path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Project manifest not found at {manifest_path}")

    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest = ProjectManifest.from_dict(payload)
    manifest.validate()

    db_path = manifest.cache_path / "picpick.db"
    run_migrations(db_path)

    with create_connection(db_path) as conn:
        rows = conn.execute("SELECT id FROM projects").fetchall()
        if len(rows) == 0:
            now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            conn.execute(
                """
                INSERT INTO projects(id, name, root_path, cache_path, created_at, updated_at, settings_json, schema_version, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'active')
                """,
                (
                    manifest.id,
                    manifest.name,
                    str(manifest.root),
                    str(manifest.cache_path),
                    now,
                    now,
                    json.dumps(manifest.settings),
                    manifest.schema_version,
                ),
            )
            conn.commit()
        if len(conn.execute("SELECT id FROM projects").fetchall()) > 1:
            raise RuntimeError("Project manifest validation failed: more than one projects row exists.")

    return manifest


def rename_project_manifest(root: str | Path, name: str) -> ProjectManifest:
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("Project name is required")
    manifest = open_project_manifest(root)
    renamed = replace(manifest, name=clean_name)
    renamed.validate()
    db_path = renamed.cache_path / "picpick.db"
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    def update_name() -> None:
        with create_connection(db_path) as conn:
            cursor = conn.execute(
                "UPDATE projects SET name=?, updated_at=? WHERE id=?",
                (clean_name, now, renamed.id),
            )
            if cursor.rowcount != 1:
                raise ValueError(f"Project {renamed.id} is missing from its database")
            conn.commit()

    get_writer(db_path).submit(update_name).result()
    manifest_path = _manifest_path(renamed.root)
    temporary = manifest_path.with_name(f"{manifest_path.name}.tmp")
    try:
        temporary.write_text(json.dumps(renamed.to_dict(), indent=2), encoding="utf-8")
        temporary.replace(manifest_path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return renamed


__all__ = [
    "ProjectManifest",
    "create_project_manifest",
    "open_project_manifest",
    "rename_project_manifest",
]
