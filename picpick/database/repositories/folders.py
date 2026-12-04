from __future__ import annotations

from pathlib import Path
from typing import Any

from picpick.database.connection import create_connection
from picpick.database.writer import get_writer


class FolderProfileRepository:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)

    def list_for_project(self, project_id: str) -> dict[str, dict[str, Any]]:
        with create_connection(self.db_path) as conn:
            rows = conn.execute(
                """SELECT folder_rel, detected_strategy, user_override
                   FROM folder_profiles WHERE project_id=?""",
                (project_id,),
            ).fetchall()
        return {str(row["folder_rel"]): dict(row) for row in rows}

    def upsert(self, profile: dict[str, Any]) -> None:
        def write() -> None:
            with create_connection(self.db_path) as conn:
                conn.execute(
                    """INSERT INTO folder_profiles(
                        project_id, folder_rel, sampled_count, median_long_side, formats_json,
                        has_exif_time_ratio, mtime_spread_seconds, detected_strategy,
                        user_override, warnings_json, probed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(project_id, folder_rel) DO UPDATE SET
                        sampled_count=excluded.sampled_count,
                        median_long_side=excluded.median_long_side,
                        formats_json=excluded.formats_json,
                        has_exif_time_ratio=excluded.has_exif_time_ratio,
                        mtime_spread_seconds=excluded.mtime_spread_seconds,
                        detected_strategy=excluded.detected_strategy,
                        user_override=COALESCE(excluded.user_override, folder_profiles.user_override),
                        warnings_json=excluded.warnings_json,
                        probed_at=excluded.probed_at""",
                    (
                        profile["project_id"],
                        profile["folder_rel"],
                        profile["sampled_count"],
                        profile["median_long_side"],
                        profile["formats_json"],
                        profile["has_exif_time_ratio"],
                        profile["mtime_spread_seconds"],
                        profile["detected_strategy"],
                        profile.get("user_override"),
                        profile["warnings_json"],
                        profile["probed_at"],
                    ),
                )
                conn.commit()

        get_writer(self.db_path).submit(write).result()


__all__ = ["FolderProfileRepository"]