"""Owns Embedding generation and storage contracts; must not run outside the configured model pipeline."""

from picpick.ai.embeddings.fake import FakeEmbeddingModel
from picpick.ai.embeddings.openclip import OpenCLIPEmbeddingModel

__all__ = ["FakeEmbeddingModel", "OpenCLIPEmbeddingModel"]
