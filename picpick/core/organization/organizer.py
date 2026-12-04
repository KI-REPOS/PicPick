from __future__ import annotations

from pathlib import Path
import logging
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageOps

from picpick.core.similarity.index import decode_embedding
from picpick.database.repositories.intelligence import IntelligenceRepository

DEFAULT_EVENT_GAP_SECONDS = 4 * 60 * 60
DEFAULT_MOMENT_GAP_SECONDS = 12.0
VISUAL_FALLBACK_DISTANCE = 0.30
logger = logging.getLogger(__name__)


def _source_bucket(image: dict[str, Any]) -> str:
    relative = str(image.get("relative_path") or "").replace("\\", "/")
    if relative:
        parts = [part for part in relative.split("/") if part]
        if len(parts) > 1:
            return parts[0]
    candidate = image.get("canonical_path") or ""
    try:
        return str(Path(candidate).parent)
    except (TypeError, ValueError):
        return ""


def group_by_time_gap(
    images: Sequence[dict[str, Any]],
    gap_seconds: float,
    *,
    embedding_vectors: dict[int, np.ndarray] | None = None,
    similarity_threshold: float = 0.14,
    time_weight: float = 0.5,
    time_scale: float = 60.0,
    visual_fallback: bool = False,
    visual_distance_threshold: float = VISUAL_FALLBACK_DISTANCE,
) -> list[dict[str, Any]]:
    if gap_seconds < 0:
        raise ValueError("gap_seconds must be non-negative")

    source_groups: dict[str, list[dict[str, Any]]] = {}
    for image in images:
        source_groups.setdefault(_source_bucket(image), []).append(image)

    def split_chain(chain: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
        if len(chain) <= 1:
            return [chain]

        vectors: list[np.ndarray] = []
        if embedding_vectors is not None:
            for image in chain:
                vector = embedding_vectors.get(int(image["id"]))
                if vector is None:
                    vectors = []
                    break
                vectors.append(np.asarray(vector, dtype=np.float32))

        if not vectors and visual_fallback:
            descriptors: list[np.ndarray] = []
            for image in chain:
                image_path = image.get("visual_path") or image.get("canonical_path")
                if not image_path:
                    return [chain]
                try:
                    with Image.open(image_path) as source:
                        thumbnail = ImageOps.exif_transpose(source).convert("RGB").resize(
                            (4, 4), Image.Resampling.BILINEAR
                        )
                        descriptors.append(np.asarray(thumbnail, dtype=np.float32) / 255.0)
                except (OSError, ValueError) as exc:
                    logger.warning("Cannot build visual moment descriptor for %s: %s", image_path, exc)
                    return [chain]

            visual_groups: list[list[dict[str, Any]]] = []
            current = [chain[0]]
            reference = descriptors[0]
            for image, descriptor in zip(chain[1:], descriptors[1:]):
                distance = float(np.mean(np.abs(descriptor - reference)))
                if distance > visual_distance_threshold:
                    visual_groups.append(current)
                    current = [image]
                    reference = descriptor
                else:
                    current.append(image)
            visual_groups.append(current)
            return visual_groups

        if not vectors:
            return [chain]

        matrix = np.stack(vectors)
        timestamps = np.array([
            float(image.get("captured_at") if image.get("captured_at") is not None else 0.0)
            for image in chain
        ], dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[0] != len(chain):
            return [chain]

        normalized = matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
        cosine_distance = 1.0 - normalized @ normalized.T
        time_distance = np.clip(np.abs(timestamps[:, None] - timestamps[None, :]) / time_scale, 0.0, 1.0)
        distance_matrix = cosine_distance + time_weight * time_distance
        np.fill_diagonal(distance_matrix, 0.0)
        distance_matrix = np.clip(distance_matrix, 0.0, None)
        grouped: dict[int, list[dict[str, Any]]] = {}
        try:
            from sklearn.cluster import AgglomerativeClustering
        except ImportError:
            current_label = 0
            reference_index = 0
            for index, image in enumerate(chain):
                if index > 0 and distance_matrix[index, reference_index] > similarity_threshold:
                    current_label += 1
                    reference_index = index
                grouped.setdefault(current_label, []).append(image)
        else:
            labels = AgglomerativeClustering(
                n_clusters=None,
                metric="precomputed",
                linkage="average",
                distance_threshold=similarity_threshold,
            ).fit_predict(distance_matrix)
            for image, label in zip(chain, labels):
                grouped.setdefault(int(label), []).append(image)
        return [items for _, items in sorted(grouped.items(), key=lambda item: item[0])]

    groups: list[list[dict[str, Any]]] = []
    for bucket_images in source_groups.values():
        ordered = sorted(
            bucket_images,
            key=lambda image: (
                0 if image.get("captured_at") is not None else 1,
                float(image.get("captured_at") or 0.0),
                int(image.get("id") or 0),
            ),
        )
        current: list[dict[str, Any]] = []
        previous_ts: float | None = None
        for image in ordered:
            timestamp = image.get("captured_at")
            ts_value = float(timestamp) if timestamp is not None else None
            if not current:
                current = [image]
                previous_ts = ts_value
                continue
            if ts_value is None:
                current.append(image)
                continue
            if previous_ts is None or ts_value - previous_ts <= gap_seconds:
                current.append(image)
            else:
                groups.extend(split_chain(current))
                current = [image]
            previous_ts = ts_value
        if current:
            groups.extend(split_chain(current))

    results: list[dict[str, Any]] = []
    for group in groups:
        if not group:
            continue
        sources = {str(image.get("captured_at_source") or "unknown") for image in group}
        timezone_known = all(bool(image.get("captured_at_timezone_known")) for image in group)
        if sources == {"exif"} and timezone_known:
            grouping_method = "capture_time_gap"
            confidence = 1.0
        elif sources == {"mtime"}:
            grouping_method = "mtime_gap"
            confidence = None
        elif sources == {"legacy_local"}:
            grouping_method = "legacy_local_time_gap"
            confidence = None
        else:
            grouping_method = "uncertain_time_gap"
            confidence = None
        results.append(
            {
                "image_ids": [int(image["id"]) for image in group],
                "start_at": float(group[0].get("captured_at") or 0.0),
                "end_at": float(group[-1].get("captured_at") or group[0].get("captured_at") or 0.0),
                "grouping_method": grouping_method,
                "confidence": confidence,
            }
        )
    return results


class Organizer:
    def __init__(self, db_path: str) -> None:
        self.db_path = Path(db_path)
        self.repository = IntelligenceRepository(db_path)

    def build_events(
        self,
        project_id: str,
        gap_seconds: float = DEFAULT_EVENT_GAP_SECONDS,
    ) -> dict[str, Any]:
        if gap_seconds <= 0:
            raise ValueError("gap_seconds must be positive")
        images = self.repository.list_project_images(project_id)
        groups = group_by_time_gap(images, gap_seconds)
        assignments = self.repository.replace_events(project_id, groups)
        return {"groups_created": len(set(assignments.values())), "image_to_event": assignments}

    def build_moments(
        self,
        event_id: int,
        burst_gap_seconds: float = DEFAULT_MOMENT_GAP_SECONDS,
    ) -> dict[str, Any]:
        if burst_gap_seconds <= 0:
            raise ValueError("burst_gap_seconds must be positive")
        project_id, images = self.repository.list_event_images(event_id)
        if project_id is None:
            raise KeyError(f"Unknown event id: {event_id}")
        for image in images:
            thumbnail_path = self.db_path.parent / "thumbs" / f"{int(image['id']):05d}.jpg"
            if thumbnail_path.is_file():
                image["visual_path"] = str(thumbnail_path)
        embedding_rows = self.repository.list_event_embedding_vectors(event_id)
        embedding_vectors: dict[int, np.ndarray] = {}
        for row in embedding_rows:
            try:
                embedding_vectors[int(row["image_id"])] = decode_embedding(row)
            except (TypeError, ValueError):
                continue
        groups = group_by_time_gap(
            images,
            burst_gap_seconds,
            embedding_vectors=embedding_vectors,
            visual_fallback=True,
        )
        moment_ids = self.repository.replace_moments(project_id, groups, event_id=event_id)
        return {"groups_created": len(moment_ids), "moment_ids": moment_ids}

    def lock_event(self, event_id: int) -> None:
        self.repository.set_event_locked(event_id, True)

    def lock_moment(self, moment_id: int) -> None:
        self.repository.set_moment_locked(moment_id, True)

    def edit_event_membership(self, event_id: int, image_ids: Sequence[int]) -> None:
        self.repository.edit_event_membership(event_id, image_ids)

    def edit_moment_membership(self, moment_id: int, image_ids: Sequence[int]) -> None:
        self.repository.edit_moment_membership(moment_id, image_ids)


__all__ = [
    "DEFAULT_EVENT_GAP_SECONDS",
    "DEFAULT_MOMENT_GAP_SECONDS",
    "Organizer",
    "group_by_time_gap",
]