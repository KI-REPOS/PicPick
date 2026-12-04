from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

import numpy as np

DEFAULT_IDENTITY_SIMILARITY_THRESHOLD = 0.363
FACE_GROUP_NEIGHBORS = 64
FACE_SIMILARITY_BLOCK_SIZE = 128


@dataclass
class _FaceCluster:
    centroid: np.ndarray
    vectors: list[np.ndarray] = field(default_factory=list)
    members: list[tuple[int, float | None]] = field(default_factory=list)


def cluster_face_embeddings(
    embeddings: Iterable[tuple[int, Sequence[float]]],
    *,
    similarity_threshold: float = DEFAULT_IDENTITY_SIMILARITY_THRESHOLD,
) -> list[list[tuple[int, float | None]]]:
    if not -1.0 <= similarity_threshold <= 1.0:
        raise ValueError("similarity_threshold must be between -1 and 1")

    clusters: list[_FaceCluster] = []
    dimension: int | None = None
    seen_face_ids: set[int] = set()
    for face_id, raw_vector in sorted(embeddings, key=lambda item: int(item[0])):
        normalized_id = int(face_id)
        if normalized_id in seen_face_ids:
            raise ValueError(f"Duplicate face id in identity input: {normalized_id}")
        seen_face_ids.add(normalized_id)
        vector = np.asarray(raw_vector, dtype=np.float32).reshape(-1)
        if vector.size == 0 or not np.isfinite(vector).all():
            raise ValueError(f"Face {normalized_id} has an empty or non-finite embedding")
        if dimension is None:
            dimension = int(vector.size)
        elif vector.size != dimension:
            raise ValueError("Face identity embeddings have inconsistent dimensions")
        norm = float(np.linalg.norm(vector))
        if not math.isfinite(norm) or norm <= 0:
            raise ValueError(f"Face {normalized_id} has a zero-length embedding")
        vector /= norm

        best_index: int | None = None
        best_similarity = -1.0
        for index, cluster in enumerate(clusters):
            similarity = float(np.dot(vector, cluster.centroid))
            if similarity > best_similarity:
                best_index = index
                best_similarity = similarity

        if best_index is None or best_similarity < similarity_threshold:
            clusters.append(_FaceCluster(vector.copy(), [vector.copy()], [(normalized_id, None)]))
            continue

        cluster = clusters[best_index]
        cluster.members.append((normalized_id, best_similarity))
        cluster.vectors.append(vector.copy())
        centroid = np.mean(cluster.vectors, axis=0)
        centroid_norm = float(np.linalg.norm(centroid))
        if centroid_norm <= 0:
            raise ValueError("Face identity cluster has a zero-length centroid")
        cluster.centroid = centroid / centroid_norm

    return [cluster.members for cluster in clusters]


def cluster_face_embeddings_complete_link(
    embeddings: Iterable[tuple[int, Sequence[float]]],
    *,
    similarity_threshold: float,
    image_ids: Mapping[int, int] | None = None,
) -> list[list[tuple[int, float | None]]]:
    """Use bounded candidates; accepted groups pass strict pair and photo checks.

    The bounded candidate graph may split identities, but it never merges a
    cluster when any cross-pair is below the threshold or from the same photo.
    """
    if not -1.0 <= similarity_threshold <= 1.0:
        raise ValueError("similarity_threshold must be between -1 and 1")

    ordered_embeddings = sorted(embeddings, key=lambda item: int(item[0]))
    face_ids: list[int] = []
    vectors: list[np.ndarray] = []
    seen_face_ids: set[int] = set()
    dimension: int | None = None
    for face_id, raw_vector in ordered_embeddings:
        normalized_id = int(face_id)
        if normalized_id in seen_face_ids:
            raise ValueError(f"Duplicate face id in identity input: {normalized_id}")
        seen_face_ids.add(normalized_id)
        vector = np.asarray(raw_vector, dtype=np.float32).reshape(-1)
        if vector.size == 0 or not np.isfinite(vector).all():
            raise ValueError(f"Face {normalized_id} has an empty or non-finite embedding")
        if dimension is None:
            dimension = int(vector.size)
        elif vector.size != dimension:
            raise ValueError("Face identity embeddings have inconsistent dimensions")
        norm = float(np.linalg.norm(vector))
        if not math.isfinite(norm) or norm <= 0:
            raise ValueError(f"Face {normalized_id} has a zero-length embedding")
        face_ids.append(normalized_id)
        vectors.append(vector / norm)

    if not vectors:
        return []

    matrix = np.asarray(vectors, dtype=np.float32)
    face_ids_array = np.asarray(face_ids, dtype=np.int64)
    if image_ids is not None and any(face_id not in image_ids for face_id in face_ids):
        raise ValueError("Face image ids are missing for one or more identity embeddings")
    image_ids_array = np.asarray(
        [int(image_ids[face_id]) for face_id in face_ids]
        if image_ids is not None
        else list(range(len(face_ids))),
        dtype=np.int64,
    )
    candidate_edges = _nearest_neighbor_pairs(
        matrix,
        face_ids_array,
        image_ids_array,
        neighbor_count=FACE_GROUP_NEIGHBORS,
        min_similarity=similarity_threshold,
    )
    candidate_edges.sort(key=lambda edge: (-edge[2], edge[0], edge[1]))

    parents = list(range(len(face_ids)))
    members = {index: [index] for index in range(len(face_ids))}
    member_images = {index: {int(image_ids_array[index])} for index in range(len(face_ids))}
    face_index_by_id = {face_id: index for index, face_id in enumerate(face_ids)}
    rejected_cluster_pairs: set[tuple[int, int]] = set()

    def find_root(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def cross_similarities_meet_threshold(left_root: int, right_root: int) -> bool:
        right_indices = np.asarray(members[right_root], dtype=np.intp)
        for start in range(0, len(members[left_root]), FACE_SIMILARITY_BLOCK_SIZE):
            left_indices = np.asarray(
                members[left_root][start : start + FACE_SIMILARITY_BLOCK_SIZE],
                dtype=np.intp,
            )
            cross_similarities = matrix[left_indices] @ matrix[right_indices].T
            if float(np.min(cross_similarities)) < similarity_threshold:
                return False
        return True

    for left_face_id, right_face_id, _ in candidate_edges:
        left_root = find_root(face_index_by_id[left_face_id])
        right_root = find_root(face_index_by_id[right_face_id])
        if left_root == right_root:
            continue
        pair_key = (min(left_root, right_root), max(left_root, right_root))
        if pair_key in rejected_cluster_pairs:
            continue
        if member_images[left_root].intersection(member_images[right_root]):
            rejected_cluster_pairs.add(pair_key)
            continue
        if not cross_similarities_meet_threshold(left_root, right_root):
            rejected_cluster_pairs.add(pair_key)
            continue

        keep_root, remove_root = pair_key
        parents[remove_root] = keep_root
        members[keep_root].extend(members.pop(remove_root))
        member_images[keep_root].update(member_images.pop(remove_root))

    clusters = [
        sorted((face_ids[index], None) for index in cluster_members)
        for cluster_members in members.values()
    ]
    return sorted(clusters, key=lambda cluster: cluster[0][0])


def _nearest_neighbor_pairs(
    vectors: np.ndarray,
    face_ids: np.ndarray,
    image_ids: np.ndarray,
    *,
    neighbor_count: int,
    min_similarity: float = -1.0,
) -> list[tuple[int, int, float]]:
    pairs: dict[tuple[int, int], float] = {}
    for start in range(0, len(face_ids), FACE_SIMILARITY_BLOCK_SIZE):
        stop = min(start + FACE_SIMILARITY_BLOCK_SIZE, len(face_ids))
        similarity_block = vectors[start:stop] @ vectors.T
        for row_offset, face_index in enumerate(range(start, stop)):
            scores = similarity_block[row_offset]
            scores[image_ids == image_ids[face_index]] = -np.inf
            scores[face_index] = -np.inf
            valid_count = int(np.isfinite(scores).sum())
            if not valid_count:
                continue
            count = min(neighbor_count, valid_count)
            nearest = np.argpartition(scores, -count)[-count:]
            nearest = nearest[np.argsort(scores[nearest])[::-1]]
            face_id = int(face_ids[face_index])
            for other_index in nearest:
                score = float(scores[int(other_index)])
                if score < min_similarity:
                    continue
                other_face_id = int(face_ids[int(other_index)])
                pair_key = tuple(sorted((face_id, other_face_id)))
                pairs[pair_key] = score
    return [(left, right, score) for (left, right), score in pairs.items()]


__all__ = [
    "DEFAULT_IDENTITY_SIMILARITY_THRESHOLD",
    "cluster_face_embeddings",
    "cluster_face_embeddings_complete_link",
]
