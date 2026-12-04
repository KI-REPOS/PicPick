from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from picpick.database.connection import create_connection
from picpick.database.writer import get_writer

DuplicateStage = Literal["exact", "near"]


class DuplicateRunRepository:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)

    def create(self, project_id: str, image_count: int, job_id: str | None = None) -> str:
        run_id = f"duplicates-{uuid4().hex}"
        now = self._now()

        def insert() -> None:
            with create_connection(self.db_path) as conn:
                conn.execute(
                    """INSERT INTO duplicate_runs(
                           id, project_id, job_id, status, image_count, exact_status,
                           near_status, started_at
                       ) VALUES (?, ?, ?, 'running', ?, 'running', 'not_run', ?)""",
                    (run_id, project_id, job_id, image_count, now),
                )
                conn.commit()

        get_writer(self.db_path).submit(insert).result()
        return run_id

    def complete_stage(
        self,
        run_id: str,
        stage: DuplicateStage,
        group_count: int,
        errors: list[str],
        *,
        final_stage: bool,
    ) -> None:
        stage_status = "partial" if errors else "succeeded"
        status_column = f"{stage}_status"
        groups_column = f"{stage}_group_count"
        errors_column = f"{stage}_errors_json"
        overall_status = "partial" if errors else "succeeded"
        completed_at = self._now() if final_stage else None

        def update() -> None:
            with create_connection(self.db_path) as conn:
                cursor = conn.execute(
                    f"""UPDATE duplicate_runs SET
                           {status_column}=?, {groups_column}=?, {errors_column}=?,
                           status=CASE WHEN ? IS NULL THEN status ELSE ? END,
                           completed_at=COALESCE(?, completed_at)
                       WHERE id=?""",
                    (
                        stage_status,
                        group_count,
                        json.dumps(errors, ensure_ascii=False),
                        completed_at,
                        overall_status,
                        completed_at,
                        run_id,
                    ),
                )
                if cursor.rowcount != 1:
                    raise KeyError(run_id)
                conn.commit()

        get_writer(self.db_path).submit(update).result()

    def fail_stage(self, run_id: str, stage: DuplicateStage, error: str) -> None:
        status_column = f"{stage}_status"
        errors_column = f"{stage}_errors_json"
        errors_value = json.dumps([error], ensure_ascii=False)
        now = self._now()

        def update() -> None:
            with create_connection(self.db_path) as conn:
                cursor = conn.execute(
                    f"""UPDATE duplicate_runs SET status='failed', {status_column}='failed',
                           {errors_column}=?, error_text=?, completed_at=?
                       WHERE id=?""",
                    (errors_value, error, now, run_id),
                )
                if cursor.rowcount != 1:
                    raise KeyError(run_id)
                conn.commit()

        get_writer(self.db_path).submit(update).result()

    def latest(self, project_id: str) -> dict[str, Any] | None:
        with create_connection(self.db_path) as conn:
            row = conn.execute(
                """SELECT id, job_id, status, image_count, exact_status,
                          exact_group_count, exact_errors_json, near_status,
                          near_group_count, near_errors_json, error_text,
                          started_at, completed_at
                   FROM duplicate_runs WHERE project_id=?
                   ORDER BY started_at DESC, rowid DESC LIMIT 1""",
                (project_id,),
            ).fetchone()
        if row is None:
            return None
        result = dict(row)
        for column in ("exact_errors_json", "near_errors_json"):
            result[column.removesuffix("_json")] = json.loads(result.pop(column))
        return result

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


__all__ = ["DuplicateRunRepository", "DuplicateStage"]
