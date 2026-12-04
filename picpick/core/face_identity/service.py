from __future__ import annotations

import hashlib
import json
import logging
import math
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from picpick.ai.face.identity import IDENTITY_MODEL_ID, _verified_model_asset
from picpick.ai.model_manager import ModelAssetManager
from picpick.ai.model_paths import shared_model_roots
from picpick.ai.registry import download_model
from picpick.core.face_identity.clustering import (
    DEFAULT_IDENTITY_SIMILARITY_THRESHOLD,
    _nearest_neighbor_pairs,
    cluster_face_embeddings,
    cluster_face_embeddings_complete_link,
)
from picpick.database.repositories.intelligence import IntelligenceRepository
from picpick.database.repositories.review import ReviewRepository

IDENTITY_ASSET_IDS = {
    "opencv_face_detection_yunet",
    "opencv_face_recognition_sface",
}
logger = logging.getLogger(__name__)
FACE_PAIR_REVIEW_SIZE = 96
FACE_PAIR_NEIGHBORS = 8
FACE_PAIR_SAME_PHOTO_LIMIT = 16
FACE_GROUP_MERGE_REVIEW_LIMIT = 96
FACE_GROUP_MERGE_NEIGHBORS = 8
FACE_GROUP_BULK_NEIGHBORS = 64


def _pairwise_threshold_metrics(
    threshold: float,
    same_scores: list[float],
    different_scores: list[float],
) -> dict[str, Any]:
    true_same = sum(score >= threshold for score in same_scores)
    false_merges = sum(score >= threshold for score in different_scores)
    true_different = len(different_scores) - false_merges
    missed_same = len(same_scores) - true_same
    predicted_same = true_same + false_merges
    return {
        "threshold": threshold,
        "true_same": true_same,
        "false_merges": false_merges,
        "missed_same": missed_same,
        "true_different": true_different,
        "precision": true_same / predicted_same if predicted_same else None,
        "same_recall": true_same / len(same_scores) if same_scores else None,
        "different_rejection_rate": (
            true_different / len(different_scores) if different_scores else None
        ),
    }


def _merge_face_groups_with_overrides(
    groups: list[list[tuple[int, float | None]]],
    merge_overrides: list[dict[str, Any]],
    image_ids: dict[int, int],
) -> list[list[tuple[int, float | None]]]:
    parent = list(range(len(groups)))
    face_group_index = {
        int(face_id): group_index
        for group_index, group in enumerate(groups)
        for face_id, _confidence in group
    }

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for override in merge_overrides:
        face_ids = override["face_ids"]
        missing = [face_id for face_id in face_ids if face_id not in face_group_index]
        if missing:
            raise ValueError(
                "Approved face-group merges no longer match current detections; "
                "restore the previous grouping before continuing"
            )
        roots = sorted({find(face_group_index[face_id]) for face_id in face_ids})
        if len(roots) < 2:
            continue
        keep = roots[0]
        for other in roots[1:]:
            parent[other] = keep

    merged: dict[int, list[tuple[int, float | None]]] = {}
    for group_index, group in enumerate(groups):
        merged.setdefault(find(group_index), []).extend(group)

    result = list(merged.values())
    for group in result:
        group_image_ids = [image_ids[int(face_id)] for face_id, _confidence in group]
        if len(set(group_image_ids)) != len(group_image_ids):
            raise ValueError(
                "Approved face-group merges would place multiple faces from one photo together"
            )
    return sorted(result, key=lambda group: min(face_id for face_id, _ in group))


def _conservative_bulk_merge_groups(
    groups: list[dict[str, Any]],
    similarity_threshold: float,
) -> list[dict[str, Any]]:
    if not groups:
        return []
    if not -1.0 <= similarity_threshold <= 1.0:
        raise ValueError("similarity_threshold must be between -1 and 1")

    face_matrices: list[np.ndarray] = []
    centroids: list[np.ndarray] = []
    group_images: list[set[int]] = []
    dimension: int | None = None
    for group in groups:
        vectors: list[np.ndarray] = []
        images: set[int] = set()
        for face in group["faces"]:
            vector = np.asarray(face["embedding"], dtype=np.float32).reshape(-1)
            if vector.size == 0 or not np.isfinite(vector).all():
                raise ValueError(f"Face {face['face_id']} has an invalid embedding")
            if dimension is None:
                dimension = int(vector.size)
            elif vector.size != dimension:
                raise ValueError("Face identity embeddings have inconsistent dimensions")
            norm = float(np.linalg.norm(vector))
            if not math.isfinite(norm) or norm <= 0:
                raise ValueError(f"Face {face['face_id']} has a zero-length embedding")
            vectors.append(vector / norm)
            images.add(int(face["image_id"]))
        if not vectors:
            raise ValueError(f"Face group {group['group_id']} has no embeddings")
        if len(images) != len(group["faces"]):
            raise ValueError(
                f"Face group {group['group_id']} contains multiple faces from one photo"
            )
        matrix = np.asarray(vectors, dtype=np.float32)
        centroid = np.mean(matrix, axis=0)
        centroid_norm = float(np.linalg.norm(centroid))
        if not math.isfinite(centroid_norm) or centroid_norm <= 0:
            raise ValueError(f"Face group {group['group_id']} has an invalid centroid")
        face_matrices.append(matrix)
        centroids.append(centroid / centroid_norm)
        group_images.append(images)

    group_count = len(groups)
    if group_count < 2:
        return groups

    centroid_matrix = np.asarray(centroids, dtype=np.float32)
    minimum_similarities = np.full(
        (group_count, group_count),
        -np.inf,
        dtype=np.float32,
    )
    candidate_pairs: list[tuple[int, int]] = []
    use_centroid_filter = similarity_threshold >= 0
    for start in range(0, group_count, 128):
        stop = min(start + 128, group_count)
        scores = centroid_matrix[start:stop] @ centroid_matrix.T
        for row_offset, group_index in enumerate(range(start, stop)):
            if use_centroid_filter:
                candidates = np.flatnonzero(
                    scores[row_offset] >= similarity_threshold - 1e-6
                )
            else:
                candidates = np.arange(group_index + 1, group_count)
            for other_index_value in candidates:
                other_index = int(other_index_value)
                if other_index <= group_index:
                    continue
                if group_images[group_index].intersection(group_images[other_index]):
                    continue
                candidate_pairs.append((group_index, other_index))

    def cross_group_minimum(
        left_index: int,
        right_index: int,
    ) -> float | None:
        left_matrix = face_matrices[left_index]
        right_matrix = face_matrices[right_index]
        minimum = 1.0
        for left_start in range(0, len(left_matrix), 128):
            left_block = left_matrix[left_start : left_start + 128]
            for right_start in range(0, len(right_matrix), 128):
                similarities = left_block @ right_matrix[
                    right_start : right_start + 128
                ].T
                block_minimum = float(np.min(similarities))
                if block_minimum < similarity_threshold:
                    return None
                minimum = min(minimum, block_minimum)
        return minimum

    eligible_edges: list[tuple[float, int, int]] = []
    for left_index, right_index in candidate_pairs:
        minimum = cross_group_minimum(left_index, right_index)
        if minimum is not None:
            minimum_similarities[left_index, right_index] = minimum
            minimum_similarities[right_index, left_index] = minimum
            eligible_edges.append((minimum, left_index, right_index))
    eligible_edges.sort(key=lambda edge: (-edge[0], edge[1], edge[2]))

    parents = list(range(group_count))
    component_groups = {index: {index} for index in range(group_count)}
    component_images = {
        index: set(group_images[index]) for index in range(group_count)
    }

    def find_root(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for _similarity, left_index, right_index in eligible_edges:
        left_root = find_root(left_index)
        right_root = find_root(right_index)
        if left_root == right_root:
            continue
        if component_images[left_root].intersection(component_images[right_root]):
            continue
        if any(
            minimum_similarities[left_group, right_group] < similarity_threshold
            for left_group in component_groups[left_root]
            for right_group in component_groups[right_root]
        ):
            continue

        keep_root, remove_root = sorted((left_root, right_root))
        parents[remove_root] = keep_root
        component_groups[keep_root].update(component_groups.pop(remove_root))
        component_images[keep_root].update(component_images.pop(remove_root))

    merged: dict[int, list[dict[str, Any]]] = {}
    for group_index, group in enumerate(groups):
        merged.setdefault(find_root(group_index), []).append(group)
    return [
        {
            "group_id": min(int(group["group_id"]) for group in component),
            "faces": [
                face
                for group in component
                for face in group["faces"]
            ],
        }
        for component in sorted(
            merged.values(),
            key=lambda items: min(int(group["group_id"]) for group in items),
        )
    ]


def _centroid_bulk_merge_groups(
    groups: list[dict[str, Any]],
    similarity_threshold: float,
) -> list[dict[str, Any]]:
    if not groups:
        return []
    if not -1.0 <= similarity_threshold <= 1.0:
        raise ValueError("similarity_threshold must be between -1 and 1")

    centroids: list[np.ndarray] = []
    group_images: list[set[int]] = []
    dimension: int | None = None
    for group in groups:
        normalized_vectors: list[np.ndarray] = []
        images: set[int] = set()
        for face in group["faces"]:
            vector = np.asarray(face["embedding"], dtype=np.float32).reshape(-1)
            if vector.size == 0 or not np.isfinite(vector).all():
                raise ValueError(f"Face {face['face_id']} has an invalid embedding")
            if dimension is None:
                dimension = int(vector.size)
            elif vector.size != dimension:
                raise ValueError("Face identity embeddings have inconsistent dimensions")
            norm = float(np.linalg.norm(vector))
            if not math.isfinite(norm) or norm <= 0:
                raise ValueError(f"Face {face['face_id']} has a zero-length embedding")
            normalized_vectors.append(vector / norm)
            images.add(int(face["image_id"]))
        if not normalized_vectors:
            raise ValueError(f"Face group {group['group_id']} has no embeddings")
        if len(images) != len(group["faces"]):
            raise ValueError(
                f"Face group {group['group_id']} contains multiple faces from one photo"
            )
        centroid = np.mean(normalized_vectors, axis=0)
        centroid_norm = float(np.linalg.norm(centroid))
        if not math.isfinite(centroid_norm) or centroid_norm <= 0:
            raise ValueError(f"Face group {group['group_id']} has an invalid centroid")
        centroids.append(centroid / centroid_norm)
        group_images.append(images)

    group_count = len(groups)
    if group_count < 2:
        return groups

    centroid_matrix = np.asarray(centroids, dtype=np.float32)
    group_ids = np.asarray(
        [int(group["group_id"]) for group in groups],
        dtype=np.int64,
    )
    candidate_edges = _nearest_neighbor_pairs(
        centroid_matrix,
        group_ids,
        np.arange(group_count, dtype=np.int64),
        neighbor_count=min(FACE_GROUP_BULK_NEIGHBORS, group_count - 1),
        min_similarity=similarity_threshold,
    )
    candidate_edges.sort(key=lambda edge: (-edge[2], edge[0], edge[1]))
    group_index_by_id = {
        int(group["group_id"]): index for index, group in enumerate(groups)
    }

    parents = list(range(group_count))
    component_groups = {index: {index} for index in range(group_count)}
    component_images = {
        index: set(group_images[index]) for index in range(group_count)
    }

    def find_root(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for left_group_id, right_group_id, _similarity in candidate_edges:
        left_index = group_index_by_id[left_group_id]
        right_index = group_index_by_id[right_group_id]
        left_root = find_root(left_index)
        right_root = find_root(right_index)
        if left_root == right_root:
            continue
        if component_images[left_root].intersection(component_images[right_root]):
            continue
        left_indices = np.asarray(
            sorted(component_groups[left_root]),
            dtype=np.intp,
        )
        right_indices = np.asarray(
            sorted(component_groups[right_root]),
            dtype=np.intp,
        )
        if float(
            np.min(centroid_matrix[left_indices] @ centroid_matrix[right_indices].T)
        ) < similarity_threshold:
            continue

        keep_root, remove_root = sorted((left_root, right_root))
        parents[remove_root] = keep_root
        component_groups[keep_root].update(component_groups.pop(remove_root))
        component_images[keep_root].update(component_images.pop(remove_root))

    merged: dict[int, list[dict[str, Any]]] = {}
    for group_index, group in enumerate(groups):
        merged.setdefault(find_root(group_index), []).append(group)
    return [
        {
            "group_id": min(int(group["group_id"]) for group in component),
            "faces": [face for group in component for face in group["faces"]],
        }
        for component in sorted(
            merged.values(),
            key=lambda items: min(int(group["group_id"]) for group in items),
        )
    ]


def _bulk_merge_groups(
    groups: list[dict[str, Any]],
    similarity_threshold: float,
    mode: str,
) -> list[dict[str, Any]]:
    if mode == "group_centroids":
        return _centroid_bulk_merge_groups(groups, similarity_threshold)
    if mode == "all_face_pairs":
        return _conservative_bulk_merge_groups(groups, similarity_threshold)
    raise ValueError("Bulk face-group merge mode must be group_centroids or all_face_pairs")


class FaceIdentityService:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.intelligence = IntelligenceRepository(self.db_path)
        self.review = ReviewRepository(self.db_path)

    def set_settings(
        self,
        project_id: str,
        *,
        face_detection_enabled: bool,
        face_quality_enabled: bool,
        face_identity_enabled: bool,
    ) -> dict[str, Any]:
        values = {
            "face_detection_enabled": face_detection_enabled,
            "face_quality_enabled": face_quality_enabled,
            "face_identity_enabled": face_identity_enabled,
        }
        if any(not isinstance(value, bool) for value in values.values()):
            raise ValueError("Face settings must be boolean")
        if face_quality_enabled and not face_detection_enabled:
            raise ValueError("Face detection must be enabled before face quality analysis")
        if face_identity_enabled and not face_detection_enabled:
            raise ValueError("Face detection must be enabled before face identity matching")
        return self.review.set_face_settings(project_id, values)

    def install_identity_asset(self, model_id: str, *, approved: bool) -> dict[str, Any]:
        if model_id not in IDENTITY_ASSET_IDS:
            raise ValueError(f"Unsupported face identity model asset: {model_id}")
        if not approved:
            raise PermissionError("Explicit user approval is required to download this model")
        assets = ModelAssetManager(self.db_path.parent).get_status()
        existing = next((asset for asset in assets if asset["model_id"] == model_id), None)
        if existing is None:
            raise KeyError(model_id)
        if existing["local_path"] and existing["status"] in {"verified", "downloaded_verified"}:
            try:
                _verified_model_asset(model_id, shared_model_roots()[0])
            except (FileNotFoundError, RuntimeError, ValueError) as exc:
                logger.warning("Re-downloading face model %s after verification failed: %s", model_id, exc)
            else:
                return existing
        manifest = download_model(model_id, user_approved=approved)
        installed = ModelAssetManager(self.db_path.parent).get_status()
        result = next((asset for asset in installed if asset["model_id"] == model_id), None)
        if result is None or result["status"] != manifest["install_state"]:
            raise RuntimeError(f"Downloaded face model '{model_id}' is not available in the shared model registry")
        return result

    def assign_project_faces(self, project_id: str) -> int:
        self._require_identity_enabled(project_id)
        embedding_rows = self.intelligence.list_face_embeddings_with_image_ids(
            project_id,
            model_id=IDENTITY_MODEL_ID,
        )
        vectors = [(face_id, vector) for face_id, _image_id, vector in embedding_rows]
        image_ids = {face_id: image_id for face_id, image_id, _vector in embedding_rows}
        grouping = self.review.get_project_settings(project_id).get("face_identity_grouping")
        if grouping is None or not vectors:
            groups = cluster_face_embeddings(
                vectors,
                similarity_threshold=DEFAULT_IDENTITY_SIMILARITY_THRESHOLD,
            )
        else:
            threshold, preprocessing_version = self._validate_face_identity_grouping(
                project_id,
                grouping,
            )
            current_versions = self.intelligence.list_face_embedding_preprocessing_versions(
                project_id,
                model_id=IDENTITY_MODEL_ID,
            )
            if current_versions != [preprocessing_version]:
                raise ValueError(
                    "Approved face grouping does not match the current embeddings; "
                    "review a fresh pair set before regrouping"
                )
            groups = cluster_face_embeddings_complete_link(
                vectors,
                similarity_threshold=threshold,
                image_ids=image_ids,
            )
        merge_overrides = self.intelligence.face_identity_group_merge_state(project_id)[
            "overrides"
        ]
        if merge_overrides:
            current_versions = self.intelligence.list_face_embedding_preprocessing_versions(
                project_id,
                model_id=IDENTITY_MODEL_ID,
            )
            for override in merge_overrides:
                if (
                    override["model_id"] != IDENTITY_MODEL_ID
                    or current_versions != [override["preprocessing_version"]]
                ):
                    raise ValueError(
                        "Approved face-group merges do not match current embeddings; "
                        "restore the previous grouping and review merges again"
                    )
            groups = _merge_face_groups_with_overrides(groups, merge_overrides, image_ids)
        return self.intelligence.replace_face_people(
            project_id,
            groups,
            require_identity_opt_in=True,
        )

    def approve_face_identity_grouping_threshold(
        self,
        project_id: str,
        *,
        similarity_threshold: float,
    ) -> int:
        self._require_identity_enabled(project_id)
        if (
            isinstance(similarity_threshold, bool)
            or not isinstance(similarity_threshold, (int, float))
            or not math.isfinite(similarity_threshold)
            or not -1.0 <= similarity_threshold <= 1.0
        ):
            raise ValueError("Face identity similarity threshold must be between -1 and 1")

        preprocessing_version = self._validated_face_pair_review_version(project_id)
        self.review.set_face_identity_grouping(
            project_id,
            similarity_threshold=float(similarity_threshold),
            model_id=IDENTITY_MODEL_ID,
            preprocessing_version=preprocessing_version,
        )
        return self.assign_project_faces(project_id)

    def face_groups(self, project_id: str) -> list[dict[str, Any]]:
        self._require_identity_enabled(project_id)
        groups = self.intelligence.list_face_groups(project_id)
        return [
            {
                **group,
                "label": f"Face {index:03d}",
            }
            for index, group in enumerate(groups, start=1)
        ]

    def face_group_images(
        self,
        project_id: str,
        person_id: int,
        *,
        offset: int = 0,
        limit: int = 48,
    ) -> dict[str, Any] | None:
        self._require_identity_enabled(project_id)
        return self.intelligence.list_face_group_images(
            project_id,
            person_id,
            offset=offset,
            limit=limit,
        )

    def face_identity_review_summary(self, project_id: str) -> dict[str, int]:
        self._require_identity_enabled(project_id)
        return self.intelligence.face_identity_review_summary(project_id)

    def prepare_face_identity_review(self, project_id: str) -> dict[str, int]:
        self._require_identity_enabled(project_id)
        summary = self.intelligence.face_identity_review_summary(project_id)
        if summary["total"]:
            return summary

        candidates = self.intelligence.list_face_identity_review_candidates(
            project_id,
            model_id=IDENTITY_MODEL_ID,
        )
        if len(candidates) < 2:
            raise ValueError("At least two embedded faces from different photos are needed for pair review")
        dimensions = {len(candidate["embedding"]) for candidate in candidates}
        if len(dimensions) != 1:
            raise ValueError("Face identity embeddings have inconsistent dimensions")
        versions = {candidate["preprocessing_version"] for candidate in candidates}
        if len(versions) != 1:
            raise ValueError("Face embeddings use mixed preprocessing versions; rerun face analysis before pair review")

        vectors = np.asarray([candidate["embedding"] for candidate in candidates], dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(candidates):
            raise ValueError("Face identity embeddings have inconsistent dimensions")
        norms = np.linalg.norm(vectors, axis=1)
        if not np.isfinite(vectors).all() or np.any(norms <= 0):
            raise ValueError("Face identity embeddings contain invalid vectors")
        vectors /= norms[:, None]
        face_ids = np.asarray([candidate["face_id"] for candidate in candidates], dtype=np.int64)
        image_ids = np.asarray([candidate["image_id"] for candidate in candidates], dtype=np.int64)

        candidates_by_image: dict[int, list[int]] = {}
        for index, image_id in enumerate(image_ids):
            candidates_by_image.setdefault(int(image_id), []).append(index)
        pair_scores: dict[tuple[int, int], float] = {}
        same_photo_pairs: list[tuple[tuple[int, int], float]] = []
        for indices in candidates_by_image.values():
            for left_index, right_index in combinations(indices, 2):
                pair_key = tuple(sorted((int(face_ids[left_index]), int(face_ids[right_index]))))
                same_photo_pairs.append(
                    (pair_key, float(np.dot(vectors[left_index], vectors[right_index])))
                )

        for left_id, right_id, score in _nearest_neighbor_pairs(
            vectors,
            face_ids,
            image_ids,
            neighbor_count=FACE_PAIR_NEIGHBORS,
        ):
            pair_scores[(left_id, right_id)] = score

        ordered_pairs = sorted(pair_scores.items(), key=lambda item: (item[1], item[0]))
        if not ordered_pairs and not same_photo_pairs:
            raise ValueError("No face pairs are available for review")

        digest = hashlib.sha256(
            f"{project_id}:{IDENTITY_MODEL_ID}:{next(iter(versions))}".encode("utf-8")
        ).digest()
        random = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        candidate_by_id = {candidate["face_id"]: candidate for candidate in candidates}
        selected: list[dict[str, Any]] = []
        face_use_count: dict[int, int] = {}
        same_photo_count = min(FACE_PAIR_SAME_PHOTO_LIMIT, len(same_photo_pairs))
        if same_photo_count:
            same_photo_indices = random.choice(
                len(same_photo_pairs),
                size=same_photo_count,
                replace=False,
            )
            for index in same_photo_indices:
                (left_id, right_id), score = same_photo_pairs[int(index)]
                left = candidate_by_id[left_id]
                right = candidate_by_id[right_id]
                selected.append(
                    {
                        "left_face_id": left_id,
                        "right_face_id": right_id,
                        "left_image_id": left["image_id"],
                        "right_image_id": right["image_id"],
                        "left_bbox": left["bbox"],
                        "right_bbox": right["bbox"],
                        "similarity": score,
                        "sample_stratum": "same_photo",
                        "model_id": IDENTITY_MODEL_ID,
                        "preprocessing_version": next(iter(versions)),
                    }
                )
                face_use_count[left_id] = face_use_count.get(left_id, 0) + 1
                face_use_count[right_id] = face_use_count.get(right_id, 0) + 1

        cross_photo_target = min(FACE_PAIR_REVIEW_SIZE - len(selected), len(ordered_pairs))
        strata = np.array_split(np.arange(len(ordered_pairs)), 3)
        target_per_stratum = [cross_photo_target // 3] * 3
        for index in range(cross_photo_target % 3):
            target_per_stratum[index] += 1
        stratum_names = ("lower", "middle", "upper")
        for stratum_index, stratum in enumerate(strata):
            required = target_per_stratum[stratum_index]
            if not required:
                continue
            order = random.permutation(stratum)
            pending = [int(index) for index in order]
            cap = 3
            chosen: list[int] = []
            for index in pending:
                left_id, right_id = ordered_pairs[index][0]
                if face_use_count.get(left_id, 0) >= cap or face_use_count.get(right_id, 0) >= cap:
                    continue
                chosen.append(index)
                face_use_count[left_id] = face_use_count.get(left_id, 0) + 1
                face_use_count[right_id] = face_use_count.get(right_id, 0) + 1
                if len(chosen) == required:
                    break
            if len(chosen) < required:
                for index in pending:
                    if index in chosen:
                        continue
                    chosen.append(index)
                    if len(chosen) == required:
                        break
            for index in chosen:
                (left_id, right_id), score = ordered_pairs[index]
                left = candidate_by_id[left_id]
                right = candidate_by_id[right_id]
                selected.append(
                    {
                        "left_face_id": left_id,
                        "right_face_id": right_id,
                        "left_image_id": left["image_id"],
                        "right_image_id": right["image_id"],
                        "left_bbox": left["bbox"],
                        "right_bbox": right["bbox"],
                        "similarity": score,
                        "sample_stratum": stratum_names[stratum_index],
                        "model_id": IDENTITY_MODEL_ID,
                        "preprocessing_version": next(iter(versions)),
                    }
                )

        self.intelligence.create_face_identity_review_pairs(project_id, selected)
        return self.intelligence.face_identity_review_summary(project_id)

    def face_identity_review_pairs(self, project_id: str) -> list[dict[str, Any]]:
        self._require_identity_enabled(project_id)
        return self.intelligence.list_face_identity_review_pairs(project_id)

    def face_identity_calibration_report(self, project_id: str) -> dict[str, Any]:
        self._require_identity_enabled(project_id)
        summary = self.intelligence.face_identity_review_summary(project_id)
        evidence = self.intelligence.list_face_identity_review_evidence(project_id)
        labels = {"same": 0, "different": 0}
        strata: dict[str, dict[str, int]] = {}
        scores_by_label: dict[str, list[float]] = {"same": [], "different": []}
        current_pairs: list[tuple[str, bool]] = []
        same_photo_same_labels = 0
        for sample in evidence:
            label = sample["label"]
            labels[label] += 1
            scores_by_label[label].append(sample["similarity"])
            stratum = sample["sample_stratum"]
            strata.setdefault(stratum, {"same": 0, "different": 0})[label] += 1
            if sample["same_photo"] and label == "same":
                same_photo_same_labels += 1
            left_person_id = sample["left_person_id"]
            right_person_id = sample["right_person_id"]
            if left_person_id is not None and right_person_id is not None:
                current_pairs.append((label, left_person_id == right_person_id))

        same_group = sum(label == "same" and matched for label, matched in current_pairs)
        false_merge = sum(label == "different" and matched for label, matched in current_pairs)
        missed_same = sum(label == "same" and not matched for label, matched in current_pairs)
        different_separated = sum(label == "different" and not matched for label, matched in current_pairs)
        negative_scores = scores_by_label["different"]
        zero_false_merge_threshold = None
        if negative_scores:
            candidate_threshold = math.nextafter(max(negative_scores), math.inf)
            if candidate_threshold <= 1.0:
                zero_false_merge_threshold = _pairwise_threshold_metrics(
                    candidate_threshold,
                    scores_by_label["same"],
                    scores_by_label["different"],
                )

        active_grouping = self.review.get_project_settings(project_id).get(
            "face_identity_grouping"
        )
        if active_grouping is None:
            active_grouping = {
                "similarity_threshold": DEFAULT_IDENTITY_SIMILARITY_THRESHOLD,
                "method": "running_centroid",
            }
        elif not isinstance(active_grouping, dict):
            raise ValueError(f"Project {project_id} has invalid face identity grouping settings")
        merge_state = self.intelligence.face_identity_group_merge_state(project_id)
        threshold_values = {
            -1.0,
            1.0,
            DEFAULT_IDENTITY_SIMILARITY_THRESHOLD,
        }
        valid_scores = sorted(
            {
                float(score)
                for score in (*scores_by_label["same"], *scores_by_label["different"])
                if -1.0 <= score <= 1.0
            }
        )
        for score in valid_scores:
            threshold_values.add(score)
        for lower, upper in zip(valid_scores, valid_scores[1:]):
            threshold_values.add(lower + (upper - lower) / 2.0)
        active_threshold = active_grouping.get("similarity_threshold")
        if (
            isinstance(active_threshold, (int, float))
            and not isinstance(active_threshold, bool)
            and math.isfinite(active_threshold)
            and -1.0 <= active_threshold <= 1.0
        ):
            threshold_values.add(float(active_threshold))
        if zero_false_merge_threshold is not None:
            threshold_values.add(float(zero_false_merge_threshold["threshold"]))
        threshold_sweep = [
            _pairwise_threshold_metrics(
                threshold,
                scores_by_label["same"],
                scores_by_label["different"],
            )
            for threshold in sorted(threshold_values)
        ]

        def score_summary(scores: list[float]) -> dict[str, float] | None:
            if not scores:
                return None
            return {
                "minimum": min(scores),
                "maximum": max(scores),
                "mean": sum(scores) / len(scores),
            }

        return {
            "total_pairs": summary["total"],
            "labeled_pairs": len(evidence),
            "remaining_pairs": summary["remaining"],
            "labels": labels,
            "strata": strata,
            "same_photo_labeled_same": same_photo_same_labels,
            "similarity_by_label": {
                label: score_summary(scores)
                for label, scores in scores_by_label.items()
            },
            "current_groups": {
                "evaluated_pairs": len(current_pairs),
                "true_same": same_group,
                "false_merges": false_merge,
                "missed_same": missed_same,
                "true_different": different_separated,
                "precision": (
                    same_group / (same_group + false_merge)
                    if same_group + false_merge
                    else None
                ),
                "same_recall": (
                    same_group / (same_group + missed_same)
                    if same_group + missed_same
                    else None
                ),
            },
            "active_grouping": active_grouping,
            "group_merge_state": {
                "restore_available": merge_state["backup"] is not None,
                "approved_merge_groups": len(merge_state["overrides"]),
            },
            "pairwise_thresholds": {
                "current": _pairwise_threshold_metrics(
                    DEFAULT_IDENTITY_SIMILARITY_THRESHOLD,
                    scores_by_label["same"],
                    scores_by_label["different"],
                ),
                "zero_false_merge_in_sample": zero_false_merge_threshold,
                "tradeoff_sweep": threshold_sweep,
                "evaluation_scope": (
                    "In-sample on nearest-neighbor and same-photo review pairs; "
                    "not a generalization estimate."
                ),
            },
        }

    def preview_face_identity_calibration(
        self,
        project_id: str,
        *,
        similarity_threshold: float,
    ) -> dict[str, Any]:
        self._require_identity_enabled(project_id)
        self._require_no_active_face_group_merges(project_id)
        threshold = self._validate_similarity_threshold(similarity_threshold)
        self._validated_face_pair_review_version(project_id)
        embedding_rows = self.intelligence.list_face_embeddings_with_image_ids(
            project_id,
            model_id=IDENTITY_MODEL_ID,
        )
        if not embedding_rows:
            raise ValueError("No stored face embeddings are available to regroup")
        vectors = [(face_id, vector) for face_id, _image_id, vector in embedding_rows]
        image_ids = {face_id: image_id for face_id, image_id, _vector in embedding_rows}
        groups = cluster_face_embeddings_complete_link(
            vectors,
            similarity_threshold=threshold,
            image_ids=image_ids,
        )
        evidence = self.intelligence.list_face_identity_review_evidence(project_id)
        scores_by_label = {
            label: [sample["similarity"] for sample in evidence if sample["label"] == label]
            for label in ("same", "different")
        }
        metrics = _pairwise_threshold_metrics(
            threshold,
            scores_by_label["same"],
            scores_by_label["different"],
        )
        group_sizes = [len(group) for group in groups]
        return {
            "similarity_threshold": threshold,
            "group_count": len(groups),
            "face_count": len(embedding_rows),
            "singleton_group_count": sum(size == 1 for size in group_sizes),
            "largest_group_size": max(group_sizes, default=0),
            "pairwise_metrics": metrics,
            "writes_performed": False,
        }

    def apply_face_identity_calibration(
        self,
        project_id: str,
        *,
        similarity_threshold: float,
    ) -> dict[str, Any]:
        self._require_identity_enabled(project_id)
        self._require_no_active_face_group_merges(project_id)
        threshold = self._validate_similarity_threshold(similarity_threshold)
        self._validated_face_pair_review_version(project_id)
        evidence = self.intelligence.list_face_identity_review_evidence(project_id)
        scores_by_label = {
            label: [sample["similarity"] for sample in evidence if sample["label"] == label]
            for label in ("same", "different")
        }
        metrics = _pairwise_threshold_metrics(
            threshold,
            scores_by_label["same"],
            scores_by_label["different"],
        )
        group_count = self.approve_face_identity_grouping_threshold(
            project_id,
            similarity_threshold=threshold,
        )
        return {
            "similarity_threshold": threshold,
            "group_count": group_count,
            "labeled_pairs": len(evidence),
            "same_pairs_matched": int(metrics["true_same"]),
            "same_pairs_missed": int(metrics["missed_same"]),
            "different_pairs_separated": int(metrics["true_different"]),
            "different_pairs_merged": int(metrics["false_merges"]),
        }

    def face_group_merge_proposals(self, project_id: str) -> dict[str, Any]:
        self._require_identity_enabled(project_id)
        groups, threshold, preprocessing_version = self._face_group_merge_context(project_id)
        merge_state = self.intelligence.face_identity_group_merge_state(project_id)
        if not groups:
            return {
                "group_count": 0,
                "candidate_threshold": threshold,
                "proposals": [],
                "restore_available": merge_state["backup"] is not None,
            }

        group_vectors: list[np.ndarray] = []
        representatives: list[dict[str, Any]] = []
        group_images: list[set[int]] = []
        group_ids: list[int] = []
        dimension: int | None = None
        for group in groups:
            normalized_faces: list[np.ndarray] = []
            for face in group["faces"]:
                vector = np.asarray(face["embedding"], dtype=np.float32).reshape(-1)
                if vector.size == 0 or not np.isfinite(vector).all():
                    raise ValueError(f"Face {face['face_id']} has an invalid embedding")
                if dimension is None:
                    dimension = int(vector.size)
                elif vector.size != dimension:
                    raise ValueError("Face identity embeddings have inconsistent dimensions")
                norm = float(np.linalg.norm(vector))
                if not math.isfinite(norm) or norm <= 0:
                    raise ValueError(f"Face {face['face_id']} has a zero-length embedding")
                normalized_faces.append(vector / norm)
            face_matrix = np.asarray(normalized_faces, dtype=np.float32)
            centroid = np.mean(face_matrix, axis=0)
            centroid_norm = float(np.linalg.norm(centroid))
            if not math.isfinite(centroid_norm) or centroid_norm <= 0:
                raise ValueError(f"Face group {group['group_id']} has an invalid centroid")
            centroid /= centroid_norm
            representative_index = int(np.argmax(face_matrix @ centroid))
            group_vectors.append(centroid)
            representatives.append(group["faces"][representative_index])
            group_images.append({int(face["image_id"]) for face in group["faces"]})
            group_ids.append(int(group["group_id"]))

        proposals: dict[tuple[int, int], dict[str, Any]] = {}
        reviewed_signatures = {
            tuple(
                sorted(
                    (
                        review["left_group_signature"],
                        review["right_group_signature"],
                    )
                )
            )
            for review in merge_state["reviews"]
            if review["model_id"] == IDENTITY_MODEL_ID
            and review["preprocessing_version"] == preprocessing_version
        }
        if len(groups) > 1:
            candidate_edges = _nearest_neighbor_pairs(
                np.asarray(group_vectors, dtype=np.float32),
                np.asarray(group_ids, dtype=np.int64),
                np.asarray(
                    [int(face["image_id"]) for face in representatives],
                    dtype=np.int64,
                ),
                neighbor_count=min(FACE_GROUP_MERGE_NEIGHBORS, len(groups) - 1),
                min_similarity=threshold,
            )
            group_by_id = {
                int(group["group_id"]): (index, group)
                for index, group in enumerate(groups)
            }
            group_signatures = {
                group_id: hashlib.sha256(
                    json.dumps(
                        sorted(int(face["face_id"]) for face in group["faces"]),
                        separators=(",", ":"),
                    ).encode("ascii")
                ).hexdigest()
                for group_id, (_index, group) in group_by_id.items()
            }
            for left_group_id, right_group_id, similarity in candidate_edges:
                left_index, left_group = group_by_id[left_group_id]
                right_index, right_group = group_by_id[right_group_id]
                if group_images[left_index].intersection(group_images[right_index]):
                    continue
                pair_key = (min(left_group_id, right_group_id), max(left_group_id, right_group_id))
                left_signature = group_signatures[pair_key[0]]
                right_signature = group_signatures[pair_key[1]]
                if tuple(sorted((left_signature, right_signature))) in reviewed_signatures:
                    continue
                left_index = group_by_id[pair_key[0]][0]
                right_index = group_by_id[pair_key[1]][0]
                left_face = representatives[left_index]
                right_face = representatives[right_index]
                proposals[pair_key] = {
                    "left_group_id": pair_key[0],
                    "right_group_id": pair_key[1],
                    "left_group_signature": left_signature,
                    "right_group_signature": right_signature,
                    "left_image_id": int(left_face["image_id"]),
                    "right_image_id": int(right_face["image_id"]),
                    "left_bbox": left_face["bbox"],
                    "right_bbox": right_face["bbox"],
                    "left_face_count": len(group_by_id[pair_key[0]][1]["faces"]),
                    "right_face_count": len(group_by_id[pair_key[1]][1]["faces"]),
                    "similarity": float(similarity),
                }
        selected = sorted(
            proposals.values(),
            key=lambda proposal: (
                -proposal["similarity"],
                proposal["left_group_id"],
                proposal["right_group_id"],
            ),
        )[:FACE_GROUP_MERGE_REVIEW_LIMIT]
        return {
            "group_count": len(groups),
            "candidate_threshold": threshold,
            "preprocessing_version": preprocessing_version,
            "proposals": selected,
            "restore_available": merge_state["backup"] is not None,
        }

    def face_group_merge_status(self, project_id: str) -> dict[str, Any]:
        self._require_identity_enabled(project_id)
        merge_state = self.intelligence.face_identity_group_merge_state(project_id)
        return {
            "restore_available": merge_state["backup"] is not None,
            "approved_merge_groups": len(merge_state["overrides"]),
        }

    def preview_bulk_face_group_merges(
        self,
        project_id: str,
        *,
        mode: str = "group_centroids",
    ) -> dict[str, Any]:
        self._require_identity_enabled(project_id)
        groups, threshold, _preprocessing_version = self._face_group_merge_context(
            project_id
        )
        merged_groups = _bulk_merge_groups(groups, threshold, mode)
        return {
            "mode": mode,
            "group_count_before": len(groups),
            "group_count_after": len(merged_groups),
            "merge_count": len(groups) - len(merged_groups),
            "face_count": sum(len(group["faces"]) for group in groups),
            "similarity_threshold": threshold,
            "writes_performed": False,
        }

    def apply_bulk_face_group_merges(
        self,
        project_id: str,
        *,
        mode: str,
        group_count_before: int,
        group_count_after: int,
        similarity_threshold: float,
    ) -> dict[str, Any]:
        self._require_identity_enabled(project_id)
        groups, threshold, preprocessing_version = self._face_group_merge_context(
            project_id
        )
        if threshold != similarity_threshold:
            raise ValueError("The active similarity threshold changed; preview the regroup again")
        merged_groups = _bulk_merge_groups(groups, threshold, mode)
        if (
            len(groups) != group_count_before
            or len(merged_groups) != group_count_after
        ):
            raise ValueError("Face groups changed since preview; preview the regroup again")
        merge_count = len(groups) - len(merged_groups)
        if merge_count == 0:
            return {
                "mode": mode,
                "group_count": len(groups),
                "merge_count": 0,
                "face_count": sum(len(group["faces"]) for group in groups),
                "similarity_threshold": threshold,
                "restore_available": self.intelligence.face_identity_group_merge_state(
                    project_id
                )["backup"]
                is not None,
            }

        merged_face_sets: list[list[int]] = []
        touched_face_ids: set[int] = set()
        original_group_faces = {
            frozenset(int(face["face_id"]) for face in group["faces"])
            for group in groups
        }
        for group in merged_groups:
            face_ids = sorted(int(face["face_id"]) for face in group["faces"])
            if frozenset(face_ids) not in original_group_faces:
                merged_face_sets.append(face_ids)
                touched_face_ids.update(face_ids)

        merge_state = self.intelligence.face_identity_group_merge_state(project_id)
        for override in merge_state["overrides"]:
            if (
                override["model_id"] != IDENTITY_MODEL_ID
                or override["preprocessing_version"] != preprocessing_version
            ):
                raise ValueError(
                    "Existing approved merges do not match current embeddings; restore them first"
                )
        next_overrides = [
            override["face_ids"]
            for override in merge_state["overrides"]
            if not touched_face_ids.intersection(override["face_ids"])
        ]
        next_overrides.extend(merged_face_sets)
        settings = self.review.get_project_settings(project_id)
        snapshot = {
            "model_id": IDENTITY_MODEL_ID,
            "preprocessing_version": preprocessing_version,
            "grouping_was_present": "face_identity_grouping" in settings,
            "grouping_json": (
                json.dumps(settings["face_identity_grouping"], ensure_ascii=False)
                if "face_identity_grouping" in settings
                else None
            ),
            "groups": [
                sorted(int(face["face_id"]) for face in group["faces"])
                for group in groups
            ],
        }
        group_count = self.intelligence.replace_face_people(
            project_id,
            [
                [(int(face["face_id"]), None) for face in group["faces"]]
                for group in merged_groups
            ],
            require_identity_opt_in=True,
            merge_snapshot=snapshot,
            merge_overrides=next_overrides,
        )
        return {
            "mode": mode,
            "group_count": group_count,
            "merge_count": merge_count,
            "face_count": sum(len(group["faces"]) for group in groups),
            "similarity_threshold": threshold,
            "restore_available": True,
        }

    def review_face_group_merge_proposal(
        self,
        project_id: str,
        *,
        left_group_id: int,
        right_group_id: int,
        decision: str,
    ) -> dict[str, Any]:
        self._require_identity_enabled(project_id)
        if decision not in {"merge", "separate"}:
            raise ValueError("Face-group review decision must be merge or separate")
        proposals = self.face_group_merge_proposals(project_id)
        proposal = next(
            (
                item
                for item in proposals["proposals"]
                if item["left_group_id"] == left_group_id
                and item["right_group_id"] == right_group_id
            ),
            None,
        )
        if proposal is None:
            raise ValueError("This face-group pair is no longer an available proposal")
        _groups, _threshold, preprocessing_version = self._face_group_merge_context(
            project_id
        )
        review = {
            "model_id": IDENTITY_MODEL_ID,
            "preprocessing_version": preprocessing_version,
            "left_group_signature": proposal["left_group_signature"],
            "right_group_signature": proposal["right_group_signature"],
            "similarity": proposal["similarity"],
        }
        if decision == "separate":
            self.intelligence.record_face_identity_group_merge_review(
                project_id,
                **review,
                decision="separate",
            )
            return {
                "decision": decision,
                "group_count": proposals["group_count"],
                "restore_available": proposals["restore_available"],
            }
        return self.apply_face_group_merge_proposals(
            project_id,
            [(left_group_id, right_group_id)],
            merge_review={**review, "decision": "merge"},
        )

    def apply_face_group_merge_proposals(
        self,
        project_id: str,
        pairs: list[tuple[int, int]],
        *,
        merge_review: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self._require_identity_enabled(project_id)
        if not pairs or len(pairs) > FACE_GROUP_MERGE_REVIEW_LIMIT:
            raise ValueError(
                f"Select between 1 and {FACE_GROUP_MERGE_REVIEW_LIMIT} group merges"
            )
        proposals = self.face_group_merge_proposals(project_id)
        allowed_pairs = {
            (proposal["left_group_id"], proposal["right_group_id"])
            for proposal in proposals["proposals"]
        }
        normalized_pairs: list[tuple[int, int]] = []
        seen_pairs: set[tuple[int, int]] = set()
        for left_group_id, right_group_id in pairs:
            if (
                isinstance(left_group_id, bool)
                or isinstance(right_group_id, bool)
                or left_group_id <= 0
                or right_group_id <= 0
                or left_group_id == right_group_id
            ):
                raise ValueError("Face-group merge selections contain an invalid group id")
            pair = tuple(sorted((int(left_group_id), int(right_group_id))))
            if pair not in allowed_pairs:
                raise ValueError(
                    "A selected group pair is no longer a valid proposal; refresh the list"
                )
            if pair in seen_pairs:
                raise ValueError("Face-group merge selections contain a duplicate pair")
            seen_pairs.add(pair)
            normalized_pairs.append(pair)

        groups, threshold, preprocessing_version = self._face_group_merge_context(project_id)
        group_by_id = {int(group["group_id"]): group for group in groups}
        parent = {group_id: group_id for group_id in group_by_id}

        def find(group_id: int) -> int:
            while parent[group_id] != group_id:
                parent[group_id] = parent[parent[group_id]]
                group_id = parent[group_id]
            return group_id

        touched_group_ids: set[int] = set()
        for left_group_id, right_group_id in normalized_pairs:
            if left_group_id not in parent or right_group_id not in parent:
                raise ValueError("A selected face group no longer exists; refresh the proposals")
            left_root = find(left_group_id)
            right_root = find(right_group_id)
            if left_root != right_root:
                parent[right_root] = left_root
            touched_group_ids.update((left_group_id, right_group_id))

        components: dict[int, list[dict[str, Any]]] = {}
        for group_id, group in group_by_id.items():
            components.setdefault(find(group_id), []).append(group)

        merged_groups: list[list[tuple[int, float | None]]] = []
        merged_face_sets: list[list[int]] = []
        touched_face_ids: set[int] = set()
        for component in components.values():
            face_rows = [face for group in component for face in group["faces"]]
            image_ids = [int(face["image_id"]) for face in face_rows]
            if len(image_ids) != len(set(image_ids)):
                raise ValueError(
                    "Selected merges would put faces from the same photo in one group; "
                    "remove one of those selections"
                )
            face_ids = sorted(int(face["face_id"]) for face in face_rows)
            merged_groups.append([(face_id, None) for face_id in face_ids])
            component_group_ids = {int(group["group_id"]) for group in component}
            if component_group_ids.intersection(touched_group_ids) and len(component) > 1:
                merged_face_sets.append(face_ids)
                touched_face_ids.update(face_ids)

        merge_state = self.intelligence.face_identity_group_merge_state(project_id)
        for override in merge_state["overrides"]:
            if (
                override["model_id"] != IDENTITY_MODEL_ID
                or override["preprocessing_version"] != preprocessing_version
            ):
                raise ValueError(
                    "Existing approved merges do not match current embeddings; restore them first"
                )
        next_overrides = [
            override["face_ids"]
            for override in merge_state["overrides"]
            if not touched_face_ids.intersection(override["face_ids"])
        ]
        next_overrides.extend(merged_face_sets)
        settings = self.review.get_project_settings(project_id)
        snapshot = {
            "model_id": IDENTITY_MODEL_ID,
            "preprocessing_version": preprocessing_version,
            "grouping_was_present": "face_identity_grouping" in settings,
            "grouping_json": (
                json.dumps(settings["face_identity_grouping"], ensure_ascii=False)
                if "face_identity_grouping" in settings
                else None
            ),
            "groups": [
                sorted(int(face["face_id"]) for face in group["faces"])
                for group in groups
            ],
        }
        group_count = self.intelligence.replace_face_people(
            project_id,
            merged_groups,
            require_identity_opt_in=True,
            merge_snapshot=snapshot,
            merge_overrides=next_overrides,
            merge_review=merge_review,
        )
        return {
            "group_count": group_count,
            "merged_group_count": len(merged_face_sets),
            "merged_face_count": sum(len(group) for group in merged_face_sets),
            "candidate_threshold": threshold,
            "restore_available": True,
        }

    def restore_face_grouping_before_merges(self, project_id: str) -> dict[str, Any]:
        self._require_identity_enabled(project_id)
        state = self.intelligence.face_identity_group_merge_state(project_id)
        backup = state["backup"]
        if backup is None:
            raise ValueError("There is no saved pre-merge face grouping to restore")
        versions = self.intelligence.list_face_embedding_preprocessing_versions(
            project_id,
            model_id=IDENTITY_MODEL_ID,
        )
        if backup["model_id"] != IDENTITY_MODEL_ID or versions != [
            backup["preprocessing_version"]
        ]:
            raise ValueError(
                "The saved grouping cannot be restored because face embeddings changed"
            )
        group_count = self.intelligence.restore_face_identity_group_merge_backup(project_id)
        if group_count is None:
            raise ValueError("There is no saved pre-merge face grouping to restore")
        grouping = self.review.get_project_settings(project_id).get("face_identity_grouping")
        return {
            "group_count": group_count,
            "similarity_threshold": (
                grouping.get("similarity_threshold")
                if isinstance(grouping, dict)
                else DEFAULT_IDENTITY_SIMILARITY_THRESHOLD
            ),
            "restore_available": False,
        }

    def _face_group_merge_context(
        self,
        project_id: str,
    ) -> tuple[list[dict[str, Any]], float, str]:
        versions = self.intelligence.list_face_embedding_preprocessing_versions(
            project_id,
            model_id=IDENTITY_MODEL_ID,
        )
        if len(versions) != 1:
            raise ValueError("Face groups require one consistent SFace preprocessing version")
        settings = self.review.get_project_settings(project_id)
        grouping = settings.get("face_identity_grouping")
        if grouping is None:
            threshold = DEFAULT_IDENTITY_SIMILARITY_THRESHOLD
            preprocessing_version = versions[0]
        else:
            threshold, preprocessing_version = self._validate_face_identity_grouping(
                project_id,
                grouping,
            )
            if versions != [preprocessing_version]:
                raise ValueError(
                    "Face grouping does not match the current embeddings; run face analysis first"
                )
        groups = self.intelligence.list_face_identity_model_groups(
            project_id,
            model_id=IDENTITY_MODEL_ID,
        )
        return groups, threshold, preprocessing_version

    @staticmethod
    def _validate_similarity_threshold(similarity_threshold: float) -> float:
        if (
            isinstance(similarity_threshold, bool)
            or not isinstance(similarity_threshold, (int, float))
            or not math.isfinite(similarity_threshold)
            or not -1.0 <= similarity_threshold <= 1.0
        ):
            raise ValueError("Face identity similarity threshold must be between -1 and 1")
        return float(similarity_threshold)

    def _require_no_active_face_group_merges(self, project_id: str) -> None:
        if self.intelligence.face_identity_group_merge_state(project_id)["backup"] is not None:
            raise ValueError(
                "Restore the pre-merge face groups before changing the similarity threshold"
            )

    def _validated_face_pair_review_version(self, project_id: str) -> str:
        summary = self.intelligence.face_identity_review_summary(project_id)
        if not summary["total"] or summary["remaining"]:
            raise ValueError("All face-pair review labels must be complete before approval")
        evidence = self.intelligence.list_face_identity_review_evidence(project_id)
        if len(evidence) != summary["total"]:
            raise ValueError("Face-pair calibration evidence is incomplete")
        versions = {
            (sample["model_id"], sample["preprocessing_version"])
            for sample in evidence
        }
        if len(versions) != 1:
            raise ValueError("Face-pair calibration contains mixed model or preprocessing versions")
        model_id, preprocessing_version = next(iter(versions))
        current_versions = self.intelligence.list_face_embedding_preprocessing_versions(
            project_id,
            model_id=IDENTITY_MODEL_ID,
        )
        if model_id != IDENTITY_MODEL_ID or current_versions != [preprocessing_version]:
            raise ValueError(
                "Face-pair calibration does not match the current embeddings; "
                "review a fresh pair set before regrouping"
            )
        labels = {sample["label"] for sample in evidence}
        if labels != {"same", "different"}:
            raise ValueError(
                "Face-pair approval requires both same-person and different-people labels"
            )
        return preprocessing_version

    @staticmethod
    def _validate_face_identity_grouping(
        project_id: str,
        grouping: Any,
    ) -> tuple[float, str]:
        if not isinstance(grouping, dict):
            raise ValueError(f"Project {project_id} has invalid face identity grouping settings")
        threshold = grouping.get("similarity_threshold")
        preprocessing_version = grouping.get("preprocessing_version")
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not math.isfinite(threshold)
            or not -1.0 <= threshold <= 1.0
            or grouping.get("model_id") != IDENTITY_MODEL_ID
            or not isinstance(preprocessing_version, str)
            or not preprocessing_version
        ):
            raise ValueError(f"Project {project_id} has invalid face identity grouping provenance")
        return float(threshold), preprocessing_version

    def label_face_identity_review_pair(
        self,
        project_id: str,
        pair_id: int,
        label: str,
    ) -> dict[str, Any] | None:
        self._require_identity_enabled(project_id)
        if label not in {"same", "different"}:
            raise ValueError("Face pair label must be 'same' or 'different'")
        return self.intelligence.label_face_identity_review_pair(project_id, pair_id, label)

    def _require_identity_enabled(self, project_id: str) -> None:
        settings = self.review.get_project_settings(project_id)
        if not settings.get("face_identity_enabled", False):
            raise PermissionError("Face identity matching is disabled for this project")


__all__ = ["FaceIdentityService", "IDENTITY_ASSET_IDS"]
