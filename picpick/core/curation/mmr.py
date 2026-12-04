from __future__ import annotations

import json
from collections import Counter
from typing import Any, Mapping, Sequence

import numpy as np

from picpick.core.similarity.index import decode_embedding
from picpick.database.repositories.intelligence import IntelligenceRepository


def _cosine(left: np.ndarray | None, right: np.ndarray | None) -> float:
    if left is None or right is None or left.shape != right.shape:
        return 0.0
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    return 0.0 if denominator == 0.0 else max(0.0, float(np.dot(left, right) / denominator))


class AlbumCurator:
    def __init__(self, db_path: str) -> None:
        self.repository = IntelligenceRepository(db_path)

    def select(
        self,
        moment_ids: Sequence[int],
        target_count: int,
        profile_id: str = "general",
        locked_image_ids: set[int] | None = None,
        *,
        embeddings: Mapping[int, Sequence[float]] | None = None,
        mmr_lambda: float = 0.7,
        progress_callback: Any | None = None,
    ) -> list[dict[str, Any]]:
        if target_count < 0:
            raise ValueError("target_count must be non-negative")
        if not 0.0 <= mmr_lambda <= 1.0:
            raise ValueError("mmr_lambda must be between 0 and 1")

        candidates = self.repository.get_album_candidates(moment_ids, profile_id)
        candidate_by_id = {int(row["id"]): row for row in candidates}
        locked_ids = {int(value) for value in (locked_image_ids or set())}
        for image_id in locked_ids:
            candidate_by_id.setdefault(
                image_id,
                {"id": image_id, "captured_at": None, "moment_id": None, "score": None},
            )

        vector_map: dict[int, np.ndarray] = {}
        if embeddings is not None:
            vector_map = {int(image_id): np.asarray(vector, dtype=np.float32) for image_id, vector in embeddings.items()}
        else:
            embedding_rows = self.repository.list_album_embeddings(list(candidate_by_id))
            counts = Counter((row["model_id"], row["preprocessing_version"]) for row in embedding_rows)
            if counts:
                vector_space = counts.most_common(1)[0][0]
                for row in embedding_rows:
                    if (row["model_id"], row["preprocessing_version"]) == vector_space:
                        image_id = int(row["image_id"])
                        if image_id not in vector_map:
                            vector_map[image_id] = decode_embedding(row)

        locked = [candidate_by_id[image_id] for image_id in locked_ids]
        selected_ids = set(locked_ids)
        occupied_moments = {int(item["moment_id"]) for item in locked if item.get("moment_id") is not None}
        selection: list[dict[str, Any]] = []
        for item in locked:
            selection.append(self._result(item, "user_locked", None, user_locked=True))

        remaining_count = max(0, target_count - len(selection))
        remaining = [
            item
            for image_id, item in candidate_by_id.items()
            if image_id not in selected_ids
            and item.get("score") is not None
            and item.get("ranking_eligible") is True
            and (item.get("moment_id") is None or int(item["moment_id"]) not in occupied_moments)
        ]
        selected_vectors = [vector_map.get(image_id) for image_id in selected_ids]
        while remaining and len(selection) < len(locked) + remaining_count:
            relevance = np.asarray([
                max(0.0, min(1.0, float(item["score"])))
                for item in remaining
            ], dtype=np.float32)

            dimension = 768
            for item in remaining:
                vector = vector_map.get(int(item["id"]))
                if vector is not None:
                    dimension = int(np.asarray(vector).size)
                    break
            candidate_vectors = np.asarray([
                vector_map.get(int(item["id"]), np.zeros((dimension,), dtype=np.float32))
                for item in remaining
            ], dtype=np.float32)
            candidate_vectors = candidate_vectors / np.maximum(
                np.linalg.norm(candidate_vectors, axis=1, keepdims=True),
                1e-12,
            )

            selected_matrix = np.asarray([
                vector
                for vector in selected_vectors
                if vector is not None
            ], dtype=np.float32)
            if selected_matrix.size:
                selected_matrix = selected_matrix / np.maximum(
                    np.linalg.norm(selected_matrix, axis=1, keepdims=True),
                    1e-12,
                )
                redundancy = np.max(candidate_vectors @ selected_matrix.T, axis=1)
                redundancy = np.clip(redundancy, 0.0, 1.0)
            else:
                redundancy = np.zeros(len(remaining), dtype=np.float32)

            utility = mmr_lambda * relevance - (1.0 - mmr_lambda) * redundancy
            best_index = int(np.argmax(utility))
            best_item = remaining[best_index]
            best_redundancy = float(redundancy[best_index])
            image_id = int(best_item["id"])
            selection.append(self._result(best_item, "mmr", best_redundancy))
            selected_ids.add(image_id)
            if best_item.get("moment_id") is not None:
                occupied_moments.add(int(best_item["moment_id"]))
            selected_vectors.append(vector_map.get(image_id))
            remaining.remove(best_item)
            if progress_callback is not None:
                progress_callback(len(selection), len(locked) + remaining_count)

        selection.sort(key=lambda item: (item.get("captured_at") is None, item.get("captured_at") or 0, item["image_id"]))
        return selection

    def curate_album(
        self,
        album_id: int,
        moment_ids: Sequence[int],
        target_count: int,
        profile_id: str = "general",
        *,
        locked_image_ids: set[int] | None = None,
        mmr_lambda: float = 0.7,
    ) -> list[dict[str, Any]]:
        locked = set(locked_image_ids or set())
        locked.update(self.repository.get_locked_album_images(album_id))
        selection = self.select(
            moment_ids,
            target_count,
            profile_id,
            locked,
            mmr_lambda=mmr_lambda,
        )
        self.repository.persist_album_selection(album_id, selection)
        return selection

    @staticmethod
    def _result(
        item: dict[str, Any],
        method: str,
        redundancy: float | None,
        *,
        user_locked: bool = False,
    ) -> dict[str, Any]:
        image_id = int(item["id"])
        reason = {
            "method": method,
            "moment_id": item.get("moment_id"),
            "score": item.get("score"),
            "redundancy": redundancy,
            "user_locked": user_locked,
        }
        return {
            "image_id": image_id,
            "moment_id": item.get("moment_id"),
            "captured_at": item.get("captured_at"),
            "score": item.get("score"),
            "user_locked": user_locked,
            "selection_reason_json": json.dumps(reason, sort_keys=True),
        }


__all__ = ["AlbumCurator"]