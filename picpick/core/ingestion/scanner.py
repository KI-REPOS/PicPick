from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from picpick.core.ingestion.decoder import PillowDecoderAdapter
from picpick.core.metadata.reader import MetadataReader
from picpick.core.probing.folder import strategy_for, strategy_reason
from picpick.core.preprocessing.profiles import DEFAULT_PROXY_PROFILE, get_proxy_preset
from picpick.database.connection import create_connection
from picpick.database.migrations.runner import run_migrations
from picpick.database.repositories.folders import FolderProfileRepository
from picpick.database.repositories.images import ImageRepository
from picpick.database.repositories.projects import ProjectRecord, ProjectRepository

_SKIP_DIRS = {"_picpick", "_wedpick"}
_SKIP_FILES = {"picpick.project.json"}
_SUPPORTED_SUFFIXES = {".jpg", ".jpeg", ".png"}


@dataclass(slots=True)
class ScanSummary:
    new: int = 0
    changed: int = 0
    missing: int = 0
    unchanged: int = 0
    skipped: int = 0
    total: int = 0


class LibraryScanner:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        run_migrations(self.db_path)
        self.image_repository = ImageRepository(self.db_path)

    def scan(self, root: str | Path, project_id: str) -> ScanSummary:
        root_path = Path(root).expanduser().resolve()
        if not root_path.exists():
            raise FileNotFoundError(root_path)

        self._ensure_project(project_id, root_path)
        with create_connection(self.db_path) as conn:
            existing_rows = conn.execute(
                """SELECT id, canonical_path, file_size, mtime_ns, file_state, width, height,
                          orientation, folder_rel
                   FROM images WHERE project_id=?""",
                (project_id,),
            ).fetchall()
            existing = {row["canonical_path"]: dict(row) for row in existing_rows}
        folder_profiles = FolderProfileRepository(self.db_path).list_for_project(project_id)
        project = ProjectRepository(self.db_path).get(project_id)
        settings = project.settings_json if project is not None else {}
        if not isinstance(settings, dict) or "raw" in settings:
            raise ValueError(f"Project {project_id} has invalid settings")
        proxy_profile = str(settings.get("proxy_profile", DEFAULT_PROXY_PROFILE))
        proxy_preset = get_proxy_preset(proxy_profile)

        seen: set[str] = set()
        summary = ScanSummary()
        for file_path in self._iter_paths(root_path):
            if file_path.suffix.lower() not in _SUPPORTED_SUFFIXES:
                self._record_skipped(project_id, file_path, "unsupported_format")
                summary.skipped += 1
                continue

            canonical = str(file_path.resolve())
            seen.add(canonical)
            try:
                probe = PillowDecoderAdapter.probe(file_path)
            except ValueError:
                self._record_skipped(project_id, file_path, "unsupported_format")
                summary.skipped += 1
                continue

            summary.total += 1
            if canonical not in existing:
                self._upsert_image(
                    project_id,
                    root_path,
                    file_path,
                    probe,
                    folder_profiles=folder_profiles,
                    max_original_dimension=proxy_preset.strategy_threshold,
                )
                summary.new += 1
                continue

            current = existing[canonical]
            if int(current["file_size"]) != int(probe["size"]) or int(current["mtime_ns"]) != int(probe["mtime_ns"]):
                self._upsert_image(
                    project_id,
                    root_path,
                    file_path,
                    probe,
                    existing_id=current["id"],
                    folder_profiles=folder_profiles,
                    max_original_dimension=proxy_preset.strategy_threshold,
                )
                summary.changed += 1
                self._mark_derivatives_stale(current["id"])
            else:
                folder_rel = str(current.get("folder_rel") or "")
                folder_profile = self._folder_profile_for(folder_profiles, folder_rel)
                image_info = {
                    "width": current.get("width"),
                    "height": current.get("height"),
                    "orientation": current.get("orientation"),
                }
                proxy_strategy = strategy_for(
                    image_info,
                    folder_profile,
                    max_original_dimension=proxy_preset.strategy_threshold,
                )
                reason = strategy_reason(
                    image_info,
                    folder_profile,
                    max_original_dimension=proxy_preset.strategy_threshold,
                )
                self._touch_image(current["id"], proxy_strategy, reason)
                summary.unchanged += 1

        for canonical_path, current in existing.items():
            if canonical_path not in seen:
                self._mark_missing(current["id"])
                summary.missing += 1

        return summary

    def _iter_paths(self, root: Path):
        for folder, dirnames, filenames in os.walk(root):
            dirnames[:] = [name for name in dirnames if name not in _SKIP_DIRS]
            for filename in filenames:
                if filename in _SKIP_FILES:
                    continue
                yield Path(folder) / filename

    def _ensure_project(self, project_id: str, root_path: Path) -> None:
        repo = ProjectRepository(self.db_path)
        if repo.get(project_id) is not None:
            return

        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        repo.upsert(
            ProjectRecord(
                id=project_id,
                name="Project",
                root_path=str(root_path),
                cache_path=str(root_path / "_picpick"),
                created_at=now,
                updated_at=now,
                settings_json={},
                schema_version=1,
                status="active",
            )
        )

    def _record_skipped(self, project_id: str, path: Path, reason: str) -> None:
        with create_connection(self.db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO skipped_files(project_id, canonical_path, reason, detail, seen_at) VALUES (?, ?, ?, ?, ?)",
                (
                    project_id,
                    str(path.resolve()),
                    reason,
                    f"unsupported or corrupt file: {path.name}",
                    datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                ),
            )
            conn.commit()

    def _upsert_image(
        self,
        project_id: str,
        root_path: Path,
        path: Path,
        probe: dict[str, Any],
        existing_id: int | None = None,
        *,
        folder_profiles: dict[str, dict[str, Any]] | None = None,
        max_original_dimension: int = 2560,
    ) -> None:
        metadata = MetadataReader().read(path)
        relative = path.relative_to(root_path).as_posix()
        folder_rel = relative.rsplit("/", 1)[0] if "/" in relative else ""
        image_info = {
            "width": probe["width"],
            "height": probe["height"],
            "orientation": metadata.orientation,
        }
        folder_profile = self._folder_profile_for(folder_profiles or {}, folder_rel)
        proxy_strategy = strategy_for(
            image_info,
            folder_profile,
            max_original_dimension=max_original_dimension,
        )
        proxy_reason = strategy_reason(
            image_info,
            folder_profile,
            max_original_dimension=max_original_dimension,
        )
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        with create_connection(self.db_path) as conn:
            if existing_id is None:
                cursor = conn.execute(
                    """
                    INSERT INTO images(
                        project_id, canonical_path, relative_path, file_name, folder_rel, extension,
                        file_size, mtime_ns, width, height, captured_at, captured_at_source, captured_at_timezone_known,
                        camera_make, camera_model, orientation, source_kind, proxy_strategy,
                        first_seen_at, last_seen_at, file_state
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        project_id,
                        str(path.resolve()),
                        relative,
                        path.name,
                        folder_rel,
                        path.suffix.lower(),
                        probe["size"],
                        probe["mtime_ns"],
                        probe["width"],
                        probe["height"],
                        metadata.captured_at,
                        metadata.captured_at_source,
                        int(metadata.captured_at_timezone_known),
                        metadata.camera_make,
                        metadata.camera_model,
                        metadata.orientation,
                        "unknown",
                        proxy_strategy,
                        now,
                        now,
                        "present",
                    ),
                )
                existing_id = cursor.lastrowid
            else:
                conn.execute(
                    """
                    UPDATE images SET
                        relative_path=?, file_name=?, folder_rel=?, extension=?, file_size=?, mtime_ns=?,
                        width=?, height=?, captured_at=?, captured_at_source=?, captured_at_timezone_known=?,
                        camera_make=?, camera_model=?,
                        orientation=?, proxy_strategy=?, last_seen_at=?, file_state='present'
                    WHERE id=?
                    """,
                    (
                        relative,
                        path.name,
                        folder_rel,
                        path.suffix.lower(),
                        probe["size"],
                        probe["mtime_ns"],
                        probe["width"],
                        probe["height"],
                        metadata.captured_at,
                        metadata.captured_at_source,
                        int(metadata.captured_at_timezone_known),
                        metadata.camera_make,
                        metadata.camera_model,
                        metadata.orientation,
                        proxy_strategy,
                        now,
                        existing_id,
                    ),
                )
            conn.commit()
        if existing_id is None:
            raise RuntimeError(f"Unable to persist proxy strategy for {path}")
        self.image_repository.set_proxy_strategy(existing_id, proxy_strategy, proxy_reason)

    @staticmethod
    def _folder_profile_for(
        folder_profiles: dict[str, dict[str, Any]],
        folder_rel: str,
    ) -> dict[str, Any]:
        if folder_rel in folder_profiles:
            return folder_profiles[folder_rel]
        top_level_folder = folder_rel.split("/", 1)[0]
        return folder_profiles.get(top_level_folder, {})

    def _touch_image(self, image_id: int, proxy_strategy: str, proxy_reason: str) -> None:
        self.image_repository.set_proxy_strategy(
            image_id,
            proxy_strategy,
            proxy_reason,
            touch_seen=True,
        )

    def _mark_missing(self, image_id: int) -> None:
        with create_connection(self.db_path) as conn:
            conn.execute(
                "UPDATE images SET file_state='missing', last_seen_at=? WHERE id=?",
                (datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), image_id),
            )
            conn.commit()

    def _mark_derivatives_stale(self, image_id: int) -> None:
        with create_connection(self.db_path) as conn:
            conn.execute("DELETE FROM image_derivatives WHERE image_id=?", (image_id,))
            conn.commit()


__all__ = ["LibraryScanner", "ScanSummary"]
