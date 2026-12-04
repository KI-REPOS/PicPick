from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from picpick.database.connection import create_connection
from picpick.database.writer import get_writer


class DerivativeRepository:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)

    def get_image_processing_record(self, image_id: int) -> dict[str, Any] | None:
        with create_connection(self.db_path) as conn:
            row = conn.execute(
                """SELECT i.id, i.project_id, i.canonical_path, i.proxy_strategy,
                          p.settings_json
                   FROM images i JOIN projects p ON p.id=i.project_id
                   WHERE i.id=?""",
                (image_id,),
            ).fetchone()
        return dict(row) if row is not None else None

    def list_project_images(self, project_id: str) -> list[dict[str, Any]]:
        with create_connection(self.db_path) as conn:
            rows = conn.execute(
                """SELECT id, canonical_path FROM images
                   WHERE project_id=? ORDER BY id""",
                (project_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def is_up_to_date(
        self,
        image_id: int,
        derivative_type: str,
        source_fingerprint: str,
        preprocessing_version: str,
        file_path: Path,
    ) -> bool:
        if not file_path.exists():
            return False
        with create_connection(self.db_path) as conn:
            row = conn.execute(
                """SELECT 1 FROM image_derivatives
                   WHERE image_id=? AND derivative_type=? AND source_fingerprint=?
                         AND preprocessing_version=? LIMIT 1""",
                (image_id, derivative_type, source_fingerprint, preprocessing_version),
            ).fetchone()
        return row is not None

    def touch(
        self,
        image_id: int,
        derivative_type: str,
        source_fingerprint: str,
        preprocessing_version: str,
    ) -> None:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        def update() -> None:
            with create_connection(self.db_path) as conn:
                conn.execute(
                    """UPDATE image_derivatives SET created_at=?
                       WHERE image_id=? AND derivative_type=? AND source_fingerprint=?
                             AND preprocessing_version=?""",
                    (now, image_id, derivative_type, source_fingerprint, preprocessing_version),
                )
                conn.commit()

        get_writer(self.db_path).submit(update).result()

    def clear_proxy_derivatives(self, image_id: int) -> None:
        def update() -> None:
            with create_connection(self.db_path) as conn:
                conn.execute(
                    "DELETE FROM image_derivatives WHERE image_id=? AND derivative_type='proxy'",
                    (image_id,),
                )
                conn.commit()

        get_writer(self.db_path).submit(update).result()

    def upsert(
        self,
        image_id: int,
        derivative_type: str,
        relative_path: str,
        *,
        is_original: int,
        width: int,
        height: int,
        quality: int,
        source_fingerprint: str,
        preprocessing_version: str,
    ) -> None:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        def update() -> None:
            with create_connection(self.db_path) as conn:
                conn.execute(
                    """
                    INSERT INTO image_derivatives(
                        image_id, derivative_type, relative_path, is_original, width, height,
                        format, quality, source_fingerprint, preprocessing_version, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(image_id, derivative_type, source_fingerprint, preprocessing_version)
                    DO UPDATE SET
                        relative_path=excluded.relative_path,
                        is_original=excluded.is_original,
                        width=excluded.width,
                        height=excluded.height,
                        format=excluded.format,
                        quality=excluded.quality,
                        created_at=excluded.created_at
                    """,
                    (
                        image_id,
                        derivative_type,
                        relative_path,
                        is_original,
                        width,
                        height,
                        Path(relative_path).suffix.lower().lstrip("."),
                        quality,
                        source_fingerprint,
                        preprocessing_version,
                        now,
                    ),
                )
                conn.commit()

        get_writer(self.db_path).submit(update).result()

    def record_failure(self, image_id: int, path: Path, exc: Exception) -> None:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        def update() -> None:
            with create_connection(self.db_path) as conn:
                conn.execute(
                    """INSERT OR REPLACE INTO skipped_files(
                           project_id, canonical_path, reason, detail, seen_at
                       ) VALUES (
                           (SELECT project_id FROM images WHERE id=?), ?,
                           'derivative_generation_failed', ?, ?
                       )""",
                    (image_id, str(path.resolve()), f"{type(exc).__name__}: {exc}", now),
                )
                conn.commit()

        get_writer(self.db_path).submit(update).result()


__all__ = ["DerivativeRepository"]
