from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def decode_embedding(row: dict[str, Any]) -> np.ndarray:
    dtype_name = str(row["dtype"]).lower()
    dtype = {"float16": np.dtype("<f2"), "float32": np.dtype("<f4"), "float64": np.dtype("<f8")}.get(dtype_name)
    if dtype is None:
        raise ValueError(f"Unsupported embedding dtype: {dtype_name}")
    dimension = int(row["dimension"])
    payload = bytes(row["vector"])
    if dimension <= 0 or len(payload) != dimension * dtype.itemsize:
        raise ValueError("Embedding blob length does not match dimension and dtype")
    return np.frombuffer(payload, dtype=dtype).astype(np.float32, copy=True)


class EmbeddingIndex:
    """Disposable normalized-vector index with optional FAISS acceleration."""

    def __init__(self, vectors: Sequence[tuple[int, np.ndarray]]) -> None:
        self.image_ids = [int(image_id) for image_id, _ in vectors]
        matrix = np.asarray([vector for _, vector in vectors], dtype=np.float32)
        if matrix.size == 0:
            self.matrix = np.empty((0, 0), dtype=np.float32)
        else:
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            self.matrix = matrix / np.maximum(norms, 1e-12)
        self._faiss_index: Any | None = None
        if self.matrix.shape[0]:
            try:
                import faiss
            except ImportError:
                pass
            else:
                self._faiss_index = faiss.IndexFlatIP(self.matrix.shape[1])
                self._faiss_index.add(self.matrix)

    def search(self, image_id: int, top_k: int) -> list[tuple[int, float]]:
        if top_k <= 0 or not self.image_ids or image_id not in self.image_ids:
            return []
        source_index = self.image_ids.index(image_id)
        limit = min(len(self.image_ids), top_k + 1)
        if self._faiss_index is not None:
            scores, indices = self._faiss_index.search(self.matrix[source_index : source_index + 1], limit)
            pairs = [(int(index), float(score)) for index, score in zip(indices[0], scores[0]) if index >= 0]
        else:
            scores = self.matrix @ self.matrix[source_index]
            indices = np.argsort(-scores)[:limit]
            pairs = [(int(index), float(scores[index])) for index in indices]
        return [
            (self.image_ids[index], score)
            for index, score in pairs
            if self.image_ids[index] != image_id
        ][:top_k]


__all__ = ["EmbeddingIndex", "decode_embedding"]