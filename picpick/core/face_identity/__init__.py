"""Owns anonymous face identity grouping; must not infer names or relationships."""

from picpick.core.face_identity.clustering import cluster_face_embeddings
from picpick.core.face_identity.service import FaceIdentityService

__all__ = ["FaceIdentityService", "cluster_face_embeddings"]
