from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from picpick.database.connection import create_connection


@dataclass(slots=True)
class JobRecord:
    id: str
    project_id: str
    job_type: str
    target_type: str | None
    target_id: str | None
    status: str
    priority: int
    attempt_count: int
    max_attempts: int
    progress_current: int
    progress_total: int | None
    skipped_count: int
    failed_count: int
    started_at: str | None
    completed_at: str | None
    created_at: str
    updated_at: str
    error_text: str | None
    idempotency_key: str
    metadata_json: dict[str, Any]


class JobQueue:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)

    def create_job(
        self,
        *,
        project_id: str,
        job_type: str,
        target_type: str | None = None,
        target_id: str | None = None,
        priority: int = 0,
        max_attempts: int = 2,
        metadata: dict[str, Any] | None = None,
        input_fingerprint: str | None = None,
        model_id: str | None = None,
        model_version: str | None = None,
        preprocessing_version: str | None = None,
        config: dict[str, Any] | None = None,
    ) -> JobRecord:
        metadata = metadata or {}
        config = config or {}
        input_fingerprint = input_fingerprint or "-"
        model_id = model_id or "-"
        model_version = model_version or "-"
        preprocessing_version = preprocessing_version or "-"
        idempotency_key = "|".join(
            [
                job_type,
                str(project_id),
                input_fingerprint,
                str(model_id),
                str(model_version),
                str(preprocessing_version),
                json.dumps(config, sort_keys=True),
            ]
        )
        digest = hashlib.sha256(idempotency_key.encode("utf-8")).hexdigest()

        with create_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM jobs WHERE idempotency_key=? LIMIT 1",
                (idempotency_key,),
            ).fetchone()
            if row is not None:
                return self._row_to_record(row)

            now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            job_id = f"{job_type}-{digest[:12]}-{uuid.uuid4().hex[:6]}"
            conn.execute(
                """
                INSERT INTO jobs(
                    id, project_id, job_type, target_type, target_id, status, priority, attempt_count,
                    max_attempts, progress_current, progress_total, skipped_count, failed_count,
                    started_at, completed_at, created_at, updated_at, error_text, idempotency_key, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    project_id,
                    job_type,
                    target_type,
                    target_id,
                    "queued",
                    priority,
                    0,
                    max_attempts,
                    0,
                    None,
                    0,
                    0,
                    None,
                    None,
                    now,
                    now,
                    None,
                    idempotency_key,
                    json.dumps(metadata, sort_keys=True),
                ),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            return self._row_to_record(row)

    def recover_running_jobs(self) -> int:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with create_connection(self.db_path) as conn:
            result = conn.execute(
                "UPDATE jobs SET status='queued', updated_at=? WHERE status='running'",
                (now,),
            )
            conn.commit()
            return result.rowcount

    def mark_running(self, job_id: str) -> None:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with create_connection(self.db_path) as conn:
            conn.execute(
                "UPDATE jobs SET status='running', started_at=COALESCE(started_at, ?), updated_at=? WHERE id=?",
                (now, now, job_id),
            )
            conn.commit()

    def mark_progress(
        self,
        job_id: str,
        *,
        progress_current: int,
        progress_total: int | None,
        skipped: int = 0,
        failed: int = 0,
    ) -> None:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with create_connection(self.db_path) as conn:
            conn.execute(
                """UPDATE jobs SET progress_current=?, progress_total=?, skipped_count=?,
                          failed_count=?, updated_at=? WHERE id=?""",
                (progress_current, progress_total, skipped, failed, now, job_id),
            )
            conn.commit()

    def mark_done(self, job_id: str, *, progress_current: int | None = None, progress_total: int | None = None, skipped: int = 0, failed: int = 0) -> None:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with create_connection(self.db_path) as conn:
            conn.execute(
                """
                UPDATE jobs SET
                    status='succeeded',
                    progress_current=COALESCE(?, progress_current),
                    progress_total=COALESCE(?, progress_total),
                    skipped_count=?,
                    failed_count=?,
                    completed_at=?,
                    updated_at=?
                WHERE id=?
                """,
                (progress_current, progress_total, skipped, failed, now, now, job_id),
            )
            conn.commit()

    def mark_failed(self, job_id: str, error_text: str | None = None, *, progress_current: int | None = None) -> None:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with create_connection(self.db_path) as conn:
            conn.execute(
                """
                UPDATE jobs SET
                    status='failed',
                    progress_current=COALESCE(?, progress_current),
                    error_text=?,
                    updated_at=?,
                    completed_at=?
                WHERE id=?
                """,
                (progress_current, error_text, now, now, job_id),
            )
            conn.commit()

    def cancel(self, job_id: str) -> None:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with create_connection(self.db_path) as conn:
            conn.execute(
                "UPDATE jobs SET status='cancelled', updated_at=?, completed_at=? WHERE id=?",
                (now, now, job_id),
            )
            conn.commit()

    def pause(self, job_id: str) -> None:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with create_connection(self.db_path) as conn:
            conn.execute(
                "UPDATE jobs SET status='paused', updated_at=? WHERE id=? AND status IN ('queued','running')",
                (now, job_id),
            )
            conn.commit()

    def resume(self, job_id: str) -> None:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with create_connection(self.db_path) as conn:
            conn.execute(
                "UPDATE jobs SET status='queued', updated_at=? WHERE id=? AND status='paused'",
                (now, job_id),
            )
            conn.commit()

    def get(self, job_id: str) -> JobRecord | None:
        with create_connection(self.db_path) as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        return self._row_to_record(row) if row is not None else None

    def next_pending(self, project_id: str | None = None) -> JobRecord | None:
        with create_connection(self.db_path) as conn:
            query = "SELECT * FROM jobs WHERE status='queued'"
            parameters: tuple[str, ...] = ()
            if project_id is not None:
                query += " AND project_id=?"
                parameters = (project_id,)
            query += " ORDER BY priority DESC, created_at ASC LIMIT 1"
            row = conn.execute(
                query,
                parameters,
            ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def is_cancelled(self, job_id: str) -> bool:
        with create_connection(self.db_path) as conn:
            row = conn.execute("SELECT status FROM jobs WHERE id=?", (job_id,)).fetchone()
            return bool(row and row["status"] == "cancelled")

    @staticmethod
    def _row_to_record(row: Any) -> JobRecord:
        metadata = row["metadata_json"]
        if isinstance(metadata, str):
            try:
                metadata = json.loads(metadata)
            except json.JSONDecodeError:
                metadata = {}
        return JobRecord(
            id=row["id"],
            project_id=row["project_id"],
            job_type=row["job_type"],
            target_type=row["target_type"],
            target_id=row["target_id"],
            status=row["status"],
            priority=int(row["priority"]),
            attempt_count=int(row["attempt_count"]),
            max_attempts=int(row["max_attempts"]),
            progress_current=int(row["progress_current"]),
            progress_total=row["progress_total"],
            skipped_count=int(row["skipped_count"]),
            failed_count=int(row["failed_count"]),
            started_at=row["started_at"],
            completed_at=row["completed_at"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            error_text=row["error_text"],
            idempotency_key=row["idempotency_key"],
            metadata_json=metadata,
        )


__all__ = ["JobQueue", "JobRecord"]
