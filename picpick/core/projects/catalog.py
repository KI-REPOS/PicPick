from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from picpick.core.projects.progress import ProjectProgressService
from picpick.database.project_manifest import ProjectManifest, open_project_manifest, rename_project_manifest


_CATALOG_LOCK = threading.RLock()
_REQUIRED_STAGES = ("scan", "probe", "preprocess", "cluster", "score")


def default_catalog_path() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA")
    if os.name == "nt" and local_app_data:
        return Path(local_app_data).expanduser() / "PicPick" / "Studio" / "projects.json"
    return Path.home() / ".local" / "share" / "PicPick" / "Studio" / "projects.json"


class ProjectCatalogService:
    def __init__(self, catalog_path: str | Path | None = None) -> None:
        self.catalog_path = Path(catalog_path) if catalog_path is not None else default_catalog_path()

    def register(self, manifest: ProjectManifest) -> dict[str, Any]:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with _CATALOG_LOCK:
            entries = self._read()
            previous = next((entry for entry in entries if entry["id"] == manifest.id), None)
            entry = {
                "id": manifest.id,
                "name": manifest.name,
                "root_path": str(manifest.root),
                "cache_path": str(manifest.cache_path),
                "created_at": previous["created_at"] if previous else now,
                "last_opened_at": now,
            }
            entries = [item for item in entries if item["id"] != manifest.id]
            entries.append(entry)
            self._write(entries)
        return self._with_status(entry)

    def list_projects(self) -> list[dict[str, Any]]:
        with _CATALOG_LOCK:
            entries = self._read()
        return [self._with_status(entry) for entry in sorted(
            entries, key=lambda item: item["last_opened_at"], reverse=True
        )]

    def rename(self, project_id: str, name: str) -> dict[str, Any]:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Project name is required")
        with _CATALOG_LOCK:
            entries = self._read()
            entry = next((item for item in entries if item["id"] == project_id), None)
            if entry is None:
                raise KeyError(project_id)
            manifest = rename_project_manifest(entry["root_path"], clean_name)
            updated = {
                **entry,
                "name": manifest.name,
                "root_path": str(manifest.root),
                "cache_path": str(manifest.cache_path),
            }
            self._write([updated if item["id"] == project_id else item for item in entries])
        return self._with_status(updated)

    def _read(self) -> list[dict[str, Any]]:
        if not self.catalog_path.exists():
            return []
        payload = json.loads(self.catalog_path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError(f"Project catalog must be a JSON list: {self.catalog_path}")
        entries = []
        for item in payload:
            if not isinstance(item, dict) or not all(
                isinstance(item.get(key), str)
                for key in ("id", "name", "root_path", "cache_path", "created_at", "last_opened_at")
            ):
                raise ValueError(f"Invalid project catalog entry in {self.catalog_path}")
            entries.append(item)
        return entries

    def _write(self, entries: list[dict[str, Any]]) -> None:
        self.catalog_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.catalog_path.with_name(f"{self.catalog_path.name}.{uuid4().hex}.tmp")
        try:
            temporary.write_text(json.dumps(entries, indent=2), encoding="utf-8")
            temporary.replace(self.catalog_path)
        finally:
            if temporary.exists():
                temporary.unlink()

    @staticmethod
    def _with_status(entry: dict[str, Any]) -> dict[str, Any]:
        manifest_path = Path(entry["root_path"]) / "picpick.project.json"
        database_path = Path(entry["cache_path"]) / "picpick.db"
        if not manifest_path.is_file() or not database_path.is_file():
            return {**entry, "status": "unavailable", "totals": None, "active_job": None}
        manifest = open_project_manifest(entry["root_path"])
        snapshot = ProjectProgressService(database_path).snapshot(manifest.id)
        if snapshot is None:
            return {**entry, "status": "unavailable", "totals": None, "active_job": None}
        jobs = snapshot.get("recent_jobs", [])
        active = next((job for job in jobs if job["status"] == "running"), None)
        if active is None:
            active = next((job for job in jobs if job["status"] == "paused"), None)
        if active is None:
            active = next((job for job in jobs if job["status"] == "queued"), None)
        if active is not None:
            status = "paused" if active["status"] == "paused" else "processing"
        else:
            states_by_type: dict[str, list[str]] = {}
            for job in jobs:
                states_by_type.setdefault(job["job_type"], []).append(job["status"])
            latest_by_type = {
                job_type: next(
                    (state for state in states if state != "cancelled"),
                    "cancelled",
                )
                for job_type, states in states_by_type.items()
            }
            if any(state == "failed" for state in latest_by_type.values()):
                status = "needs_attention"
            elif all(latest_by_type.get(stage) == "succeeded" for stage in _REQUIRED_STAGES):
                status = "completed"
            elif latest_by_type:
                status = "incomplete"
            else:
                status = "not_started"
        return {
            **entry,
            "name": snapshot["name"],
            "status": status,
            "totals": snapshot["totals"],
            "active_job": (
                {
                    "id": active["id"],
                    "job_type": active["job_type"],
                    "status": active["status"],
                    "progress_current": active["progress_current"],
                    "progress_total": active["progress_total"],
                }
                if active is not None
                else None
            ),
        }


__all__ = ["ProjectCatalogService", "default_catalog_path"]
