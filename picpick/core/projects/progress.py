from __future__ import annotations

from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from picpick.core.preprocessing.profiles import get_proxy_preset, list_proxy_presets
from picpick.database.repositories.review import ReviewRepository
from picpick.workers.queue import JobQueue

JobAction = Literal["pause", "resume", "cancel"]
UI_STAGES = {"scan", "probe", "preprocess", "embed", "faces", "quality", "cluster", "score", "curate"}


class ProjectProgressService:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.repository = ReviewRepository(self.db_path)
        self.queue = JobQueue(self.db_path)

    def snapshot(self, project_id: str) -> dict[str, Any] | None:
        snapshot = self.repository.project_snapshot(project_id)
        if snapshot is None:
            return None
        selected = get_proxy_preset(snapshot.pop("proxy_profile"))
        snapshot["proxy_settings"] = {
            "selected": selected.to_dict(),
            "available": list_proxy_presets(),
        }
        return snapshot

    def image_why(self, project_id: str, image_id: int, profile_id: str = "general") -> dict[str, Any] | None:
        return self.repository.image_why(project_id, image_id, profile_id)

    def set_folder_override(self, project_id: str, folder_rel: str, strategy: str) -> None:
        profile = self.repository.get_proxy_profile(project_id)
        preset = get_proxy_preset(profile)
        self.repository.set_folder_override(
            project_id,
            folder_rel,
            strategy,
            max_original_dimension=preset.strategy_threshold,
        )

    def set_proxy_profile(self, project_id: str, profile: str) -> dict[str, Any]:
        preset = get_proxy_preset(profile)
        self.repository.set_proxy_profile(project_id, preset.profile)
        return {
            "selected": preset.to_dict(),
            "available": list_proxy_presets(),
        }

    def enqueue_stage(self, project_id: str, job_type: str, metadata: dict[str, Any] | None = None):
        if job_type not in UI_STAGES:
            raise ValueError(f"Unsupported stage: {job_type}")
        metadata = dict(metadata or {})
        metadata.setdefault("device", "cpu")
        metadata.setdefault("ram_mb", None)
        metadata.setdefault("vram_mb", None)
        return self.queue.create_job(
            project_id=project_id,
            job_type=job_type,
            priority=1,
            metadata=metadata,
            input_fingerprint=uuid4().hex,
            config=metadata,
        )

    def retry_file(self, project_id: str, image_id: int) -> Any:
        image = self.repository.image_why(project_id, image_id)
        if image is None:
            raise KeyError(image_id)
        return self.queue.create_job(
            project_id=project_id,
            job_type="preprocess",
            target_type="image",
            target_id=str(image_id),
            priority=2,
            metadata={"retry_image_id": image_id},
            input_fingerprint=f"retry:{image_id}:{uuid4().hex}",
        )

    def control_job(self, project_id: str, job_id: str, action: JobAction) -> dict[str, Any] | None:
        job = self.queue.get(job_id)
        if job is None or job.project_id != project_id:
            return None
        if action == "pause":
            self.queue.pause(job_id)
        elif action == "resume":
            self.queue.resume(job_id)
        elif action == "cancel":
            self.queue.cancel(job_id)
        else:
            raise ValueError(f"Unsupported job action: {action}")
        updated = self.queue.get(job_id)
        return {"job_id": job_id, "status": updated.status if updated else job.status}


__all__ = ["ProjectProgressService", "UI_STAGES"]