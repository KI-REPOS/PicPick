from __future__ import annotations

from pathlib import Path
from typing import Any

from picpick.database.repositories.compat import (
    get_clusters,
    get_v2_clusters,
    get_compat_faces,
    get_image_media,
    get_job_status,
    get_project_status,
)


class CompatibilityService:
    def __init__(
        self,
        db_path: str | Path,
        project_id: str,
        cache_path: str | Path,
    ) -> None:
        self.db_path = Path(db_path)
        self.project_id = project_id
        self.cache_path = Path(cache_path).expanduser().resolve()

    def clusters(self) -> list[list[dict[str, Any]]]:
        return get_clusters(self.db_path, self.project_id)

    def clusters_v2(self) -> list[list[dict[str, Any]]]:
        return get_v2_clusters(self.db_path, self.project_id)

    def faces(self, image_id: int) -> list[dict[str, Any]] | None:
        return get_compat_faces(self.db_path, self.project_id, image_id)

    def media_path(self, kind: str, image_id: int) -> Path | None:
        media = get_image_media(self.db_path, self.project_id, image_id)
        if media is None:
            return None
        original = Path(media["canonical_path"])
        if kind == "full":
            return original if original.is_file() else None
        derivative_type = "thumb" if kind == "thumb" else "proxy"
        derivative = media["derivatives"].get(derivative_type)
        if derivative is not None and derivative["is_original"]:
            return original if original.is_file() else None
        if derivative is not None:
            stored_path = Path(derivative["relative_path"])
            candidate = stored_path if stored_path.is_absolute() else self.cache_path / stored_path
            try:
                candidate.resolve().relative_to(self.cache_path)
            except ValueError:
                candidate = self.cache_path / ("thumbs" if kind == "thumb" else "derivatives") / f"{image_id:05d}.jpg"
            if candidate.is_file():
                return candidate
        fallback = self.cache_path / ("thumbs" if kind == "thumb" else "derivatives") / f"{image_id:05d}.jpg"
        if fallback.is_file():
            return fallback
        if media["proxy_strategy"] == "use_as_is":
            return original if original.is_file() else None
        return None

    def project_status(self) -> dict[str, Any] | None:
        return get_project_status(self.db_path, self.project_id)

    def job_status(self, job_id: str) -> dict[str, Any] | None:
        return get_job_status(self.db_path, job_id)


__all__ = ["CompatibilityService"]