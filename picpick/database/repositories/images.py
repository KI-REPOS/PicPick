from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from picpick.database.connection import create_connection


@dataclass(slots=True)
class ImageRecord:
    id: int | None = None
    project_id: str | None = None
    canonical_path: str | None = None
    relative_path: str | None = None
    file_name: str | None = None
    folder_rel: str = ""
    extension: str | None = None
    file_size: int = 0
    mtime_ns: int = 0
    content_sha256: str | None = None
    perceptual_hash: str | None = None
    width: int | None = None
    height: int | None = None
    captured_at: float | None = None
    captured_at_source: str | None = None
    captured_at_timezone_known: bool = False
    camera_make: str | None = None
    camera_model: str | None = None
    orientation: int | None = None
    source_kind: str = "unknown"
    proxy_strategy: str | None = None
    proxy_strategy_reason: str = "legacy_strategy"
    first_seen_at: str | None = None
    last_seen_at: str | None = None
    file_state: str = "present"


class ImageRepository:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)

    def _connect(self):
        return create_connection(self.db_path)

    def upsert(self, record: ImageRecord) -> ImageRecord:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        values = (
            record.project_id,
            record.canonical_path,
            record.relative_path,
            record.file_name,
            record.folder_rel,
            record.extension,
            record.file_size,
            record.mtime_ns,
            record.content_sha256,
            record.perceptual_hash,
            record.width,
            record.height,
            record.captured_at,
            record.captured_at_source,
            int(record.captured_at_timezone_known),
            record.camera_make,
            record.camera_model,
            record.orientation,
            record.source_kind,
            record.proxy_strategy,
            record.proxy_strategy_reason,
            record.first_seen_at or now,
            record.last_seen_at or now,
            record.file_state,
        )
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO images(
                    project_id, canonical_path, relative_path, file_name, folder_rel, extension,
                    file_size, mtime_ns, content_sha256, perceptual_hash,
                    width, height, captured_at, captured_at_source, captured_at_timezone_known,
                    camera_make, camera_model,
                    orientation, source_kind, proxy_strategy, proxy_strategy_reason,
                    first_seen_at, last_seen_at, file_state
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(project_id, canonical_path) DO UPDATE SET
                    relative_path = excluded.relative_path,
                    file_name = excluded.file_name,
                    folder_rel = excluded.folder_rel,
                    extension = excluded.extension,
                    file_size = excluded.file_size,
                    mtime_ns = excluded.mtime_ns,
                    content_sha256 = excluded.content_sha256,
                    perceptual_hash = excluded.perceptual_hash,
                    width = excluded.width,
                    height = excluded.height,
                    captured_at = excluded.captured_at,
                    captured_at_source = excluded.captured_at_source,
                    captured_at_timezone_known = excluded.captured_at_timezone_known,
                    camera_make = excluded.camera_make,
                    camera_model = excluded.camera_model,
                    orientation = excluded.orientation,
                    source_kind = excluded.source_kind,
                    proxy_strategy = excluded.proxy_strategy,
                    proxy_strategy_reason = excluded.proxy_strategy_reason,
                    last_seen_at = excluded.last_seen_at,
                    file_state = excluded.file_state
                """,
                values,
            )
            conn.commit()
            if record.id is None:
                record.id = cursor.lastrowid if cursor.lastrowid else None
        return record

    def set_proxy_strategy(
        self,
        image_id: int,
        strategy: str,
        reason: str,
        *,
        touch_seen: bool = False,
    ) -> None:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self._connect() as conn:
            if touch_seen:
                conn.execute(
                    """UPDATE images SET proxy_strategy=?, proxy_strategy_reason=?,
                           file_state='present', last_seen_at=?
                       WHERE id=?""",
                    (strategy, reason, now, image_id),
                )
            else:
                conn.execute(
                    "UPDATE images SET proxy_strategy=?, proxy_strategy_reason=? WHERE id=?",
                    (strategy, reason, image_id),
                )
            conn.commit()

    def get(self, image_id: int) -> ImageRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM images WHERE id=?",
                (image_id,),
            ).fetchone()
        if row is None:
            return None
        return self._row_to_record(row)

    def list_by_state(self, state: str | None = None) -> list[ImageRecord]:
        query = "SELECT * FROM images"
        params: tuple[Any, ...] = ()
        if state is not None:
            query += " WHERE file_state = ?"
            params = (state,)
        query += " ORDER BY id"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_record(row) for row in rows]

    @staticmethod
    def _row_to_record(row: Any) -> ImageRecord:
        return ImageRecord(
            id=row["id"],
            project_id=row["project_id"],
            canonical_path=row["canonical_path"],
            relative_path=row["relative_path"],
            file_name=row["file_name"],
            folder_rel=row["folder_rel"],
            extension=row["extension"],
            file_size=row["file_size"],
            mtime_ns=row["mtime_ns"],
            content_sha256=row["content_sha256"],
            perceptual_hash=row["perceptual_hash"],
            width=row["width"],
            height=row["height"],
            captured_at=row["captured_at"],
            captured_at_source=row["captured_at_source"],
            captured_at_timezone_known=bool(row["captured_at_timezone_known"]),
            camera_make=row["camera_make"],
            camera_model=row["camera_model"],
            orientation=row["orientation"],
            source_kind=row["source_kind"],
            proxy_strategy=row["proxy_strategy"],
            proxy_strategy_reason=row["proxy_strategy_reason"],
            first_seen_at=row["first_seen_at"],
            last_seen_at=row["last_seen_at"],
            file_state=row["file_state"],
        )


__all__ = ["ImageRecord", "ImageRepository"]
