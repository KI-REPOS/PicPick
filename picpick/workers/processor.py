from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

from picpick.database.repositories.review import ReviewRepository
from picpick.workers.queue import JobQueue
from picpick.workers.stages import (
    ClusterStageHandler,
    CurateStageHandler,
    EmbedStageHandler,
    AestheticStageHandler,
    FaceStageHandler,
    PreprocessStageHandler,
    ProbeStageHandler,
    ScanStageHandler,
    ScoreStageHandler,
)

logger = logging.getLogger(__name__)


class PersistentStageWorker:
    def __init__(self, db_path: str | Path, project_id: str, *, poll_seconds: float = 0.25) -> None:
        self.db_path = Path(db_path)
        self.project_id = project_id
        self.poll_seconds = poll_seconds
        self.queue = JobQueue(self.db_path)
        self.repository = ReviewRepository(self.db_path)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name=f"picpick-worker-{self.project_id[:8]}", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10.0)
        self._thread = None

    def _run(self) -> None:
        self.queue.recover_running_jobs()
        while not self._stop.is_set():
            try:
                job = self.queue.next_pending(self.project_id)
                if job is None:
                    self._stop.wait(self.poll_seconds)
                    continue
                self._run_job(job.id, job.job_type, job.metadata_json)
            except Exception:
                logger.exception("Worker loop failed for project %s; continuing", self.project_id)
                self._stop.wait(self.poll_seconds)

    def _run_job(self, job_id: str, job_type: str, metadata: dict[str, Any]) -> None:
        job = self.queue.get(job_id)
        if job is None or job.status != "queued":
            return
        snapshot = self.repository.project_snapshot(self.project_id)
        if snapshot is None:
            self.queue.mark_failed(job_id, "Project record not found")
            return

        self.queue.mark_running(job_id)
        root = str(snapshot["root_path"])
        handlers = {
            "scan": ScanStageHandler(str(self.db_path)),
            "probe": ProbeStageHandler(str(self.db_path)),
            "preprocess": PreprocessStageHandler(str(self.db_path), str(snapshot["cache_path"])),
            "embed": EmbedStageHandler(str(self.db_path)),
            "faces": FaceStageHandler(str(self.db_path)),
            "quality": AestheticStageHandler(str(self.db_path)),
            "cluster": ClusterStageHandler(str(self.db_path)),
            "curate": CurateStageHandler(str(self.db_path)),
            "score": ScoreStageHandler(str(self.db_path)),
        }
        handler = handlers.get(job_type)
        if handler is None:
            self.queue.mark_failed(job_id, f"Unsupported stage: {job_type}")
            return

        try:
            run_kwargs = {
                "project_id": self.project_id,
                "root": root,
                "progress_callback": lambda current, total: self._report_progress(job_id, current, total),
                **metadata,
            }
            if job_type == "faces":
                project_settings = snapshot.get("settings")
                if not isinstance(project_settings, dict):
                    self.queue.mark_failed(job_id, "Project settings must be a JSON object")
                    return
                run_kwargs["project_settings"] = project_settings
            result = handler.run(
                **run_kwargs,
            )
            latest = self.queue.get(job_id)
            if latest is None or latest.status in {"cancelled", "paused"}:
                return
            if self._stop.is_set():
                return
            if result.get("status") in {"failed", "interrupted"}:
                error = result.get("error")
                if not isinstance(error, str) or not error:
                    error = f"Stage {job_type} reported {result['status']}"
                self.queue.mark_failed(job_id, error, progress_current=0)
                return
            total, skipped, failed = self._result_counts(result)
            self.queue.mark_progress(
                job_id,
                progress_current=total,
                progress_total=total,
                skipped=skipped,
                failed=failed,
            )
            self.queue.mark_done(
                job_id,
                progress_current=total,
                progress_total=total,
                skipped=skipped,
                failed=failed,
            )
        except Exception as exc:
            logger.exception("Stage %s failed for job %s", job_type, job_id)
            latest = self.queue.get(job_id)
            if latest is not None and latest.status not in {"cancelled", "paused"}:
                self.queue.mark_failed(job_id, f"{type(exc).__name__}: {exc}")

    def _report_progress(self, job_id: str, current: int, total: int) -> bool:
        self.queue.mark_progress(job_id, progress_current=current, progress_total=total)
        while not self._stop.is_set():
            job = self.queue.get(job_id)
            if job is None or job.status == "cancelled":
                return False
            if job.status == "paused":
                self._stop.wait(self.poll_seconds)
                continue
            if job.status == "queued":
                self.queue.mark_running(job_id)
            return True
        return False

    @staticmethod
    def _result_counts(result: dict[str, Any]) -> tuple[int, int, int]:
        summary = result.get("summary")
        if isinstance(summary, dict):
            return (
                int(summary.get("total", 0)),
                int(summary.get("skipped", 0)),
                int(summary.get("failed", 0)),
            )
        results = result.get("results")
        if isinstance(results, list):
            return (
                len(results),
                sum(bool(item.get("skipped")) for item in results if isinstance(item, dict)),
                sum(bool(item.get("failed")) for item in results if isinstance(item, dict)),
            )
        scores = result.get("scores")
        if isinstance(scores, list):
            return len(scores), 0, 0
        errors = result.get("errors")
        return max(1, len(errors) if isinstance(errors, list) else 1), 0, len(errors) if isinstance(errors, list) else 0


__all__ = ["PersistentStageWorker"]