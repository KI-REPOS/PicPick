from __future__ import annotations

import hashlib
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from picpick.core.similarity.index import EmbeddingIndex, decode_embedding
from picpick.database.repositories.intelligence import IntelligenceRepository

logger = logging.getLogger(__name__)


def _partial_hash(path: Path, chunk_size: int = 65536) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        digest.update(file.read(chunk_size))
        file.seek(max(0, path.stat().st_size - chunk_size))
        digest.update(file.read(chunk_size))
    return digest.hexdigest()


def _full_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _connected_components(nodes: Iterable[int], edges: Iterable[tuple[int, int]]) -> list[list[int]]:
    adjacency: dict[int, set[int]] = defaultdict(set)
    for left, right in edges:
        adjacency[left].add(right)
        adjacency[right].add(left)
    visited: set[int] = set()
    groups: list[list[int]] = []
    for node in nodes:
        if node in visited or not adjacency[node]:
            continue
        pending = [node]
        visited.add(node)
        group: list[int] = []
        while pending:
            current = pending.pop()
            group.append(current)
            for neighbor in adjacency[current] - visited:
                visited.add(neighbor)
                pending.append(neighbor)
        if len(group) > 1:
            groups.append(sorted(group))
    return groups


def _cosine_distance(left: np.ndarray, right: np.ndarray) -> float:
    left_norm = float(np.linalg.norm(left))
    right_norm = float(np.linalg.norm(right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 1.0
    similarity = float(np.dot(left, right) / (left_norm * right_norm))
    return 1.0 - max(-1.0, min(1.0, similarity))


class SimilarityService:
    def __init__(self, db_path: str | Path) -> None:
        self.repository = IntelligenceRepository(db_path)
        self.last_errors: list[str] = []

    def find_exact_duplicates(self, project_id: str) -> list[list[int]]:
        self.last_errors = []
        images = self.repository.list_project_images(project_id)
        by_size: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for image in images:
            by_size[int(image["file_size"])].append(image)

        duplicate_groups: list[list[int]] = []
        for same_size in by_size.values():
            if len(same_size) < 2:
                continue
            by_partial: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for image in same_size:
                path = Path(image["canonical_path"])
                try:
                    by_partial[_partial_hash(path)].append(image)
                except OSError as exc:
                    message = f"image {image['id']} could not be partially hashed: {exc}"
                    self.last_errors.append(message)
                    logger.warning(message)
            for candidates in by_partial.values():
                if len(candidates) < 2:
                    continue
                by_full: dict[str, list[int]] = defaultdict(list)
                for image in candidates:
                    try:
                        digest = _full_hash(Path(image["canonical_path"]))
                    except OSError as exc:
                        message = f"image {image['id']} could not be fully hashed: {exc}"
                        self.last_errors.append(message)
                        logger.warning(message)
                        continue
                    self.repository.update_content_hash(int(image["id"]), digest)
                    by_full[digest].append(int(image["id"]))
                duplicate_groups.extend(group for group in by_full.values() if len(group) > 1)

        self.repository.replace_image_groups(project_id, "exact_duplicate", duplicate_groups)
        return duplicate_groups

    def find_near_duplicates(
        self,
        project_id: str,
        threshold: float = 0.14,
        *,
        model_id: str | None = None,
        preprocessing_version: str | None = None,
        phash_max_distance: int = 8,
    ) -> list[list[int]]:
        if threshold < 0.0:
            raise ValueError("threshold must be non-negative")
        self.last_errors = []
        images = self.repository.list_project_images(project_id)
        edges: set[tuple[int, int]] = set()
        hash_rows = [row for row in images if row.get("perceptual_hash")]
        for index, left in enumerate(hash_rows):
            try:
                left_hash = int(str(left["perceptual_hash"]), 16)
            except ValueError as exc:
                message = f"image {left['id']} has an invalid perceptual hash: {exc}"
                self.last_errors.append(message)
                logger.warning(message)
                continue
            for right in hash_rows[index + 1 :]:
                try:
                    right_hash = int(str(right["perceptual_hash"]), 16)
                except ValueError as exc:
                    message = f"image {right['id']} has an invalid perceptual hash: {exc}"
                    self.last_errors.append(message)
                    logger.warning(message)
                    continue
                if (left_hash ^ right_hash).bit_count() <= phash_max_distance:
                    edges.add((int(left["id"]), int(right["id"])))

        embeddings = self.repository.list_embedding_vectors(
            project_id, model_id=model_id, preprocessing_version=preprocessing_version
        )
        decoded: list[tuple[int, str, str, np.ndarray]] = []
        for row in embeddings:
            try:
                vector = decode_embedding(row)
            except (TypeError, ValueError) as exc:
                message = f"embedding for image {row['image_id']} was skipped: {exc}"
                self.last_errors.append(message)
                logger.warning(message)
                continue
            decoded.append((int(row["image_id"]), str(row["model_id"]), str(row["preprocessing_version"]), vector))
        for index, (left_id, left_model, left_version, left_vector) in enumerate(decoded):
            for right_id, right_model, right_version, right_vector in decoded[index + 1 :]:
                if left_model != right_model or left_version != right_version:
                    continue
                if left_vector.shape != right_vector.shape:
                    continue
                if _cosine_distance(left_vector, right_vector) <= threshold:
                    edges.add((left_id, right_id))

        groups = _connected_components((int(row["id"]) for row in images), edges)
        self.repository.replace_image_groups(project_id, "near_duplicate", groups)
        return groups

    def search_similar(
        self,
        image_id: int,
        top_k: int,
        model_id: str,
        *,
        preprocessing_version: str = "clip-v2-aspect-224",
    ) -> list[dict[str, Any]]:
        if top_k <= 0:
            return []
        project_id = self.repository.get_project_for_image(image_id)
        if project_id is None:
            raise KeyError(f"Unknown image id: {image_id}")
        records = self.repository.list_embedding_vectors(
            project_id, model_id=model_id, preprocessing_version=preprocessing_version
        )
        vectors = [(int(record["image_id"]), decode_embedding(record)) for record in records]
        index = EmbeddingIndex(vectors)
        hits = index.search(image_id, top_k)
        return [{"image_id": hit[0], "similarity": hit[1]} for hit in hits]


__all__ = ["SimilarityService"]