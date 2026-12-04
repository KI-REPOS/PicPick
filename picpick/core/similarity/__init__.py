"""Owns SHA-256, pHash, vector search, and typed relations; must not collapse all relations into one cluster."""

from picpick.core.similarity.index import EmbeddingIndex, decode_embedding
from picpick.core.similarity.service import SimilarityService

__all__ = ["EmbeddingIndex", "SimilarityService", "decode_embedding"]
