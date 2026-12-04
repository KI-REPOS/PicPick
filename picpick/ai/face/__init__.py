"""Owns Face detection, quality checks, and opt-in identity matching; must not infer family relationships."""

from __future__ import annotations

from typing import Any

from picpick.ai.face.detection import OpenCVFaceDetector
from picpick.ai.face.landmarker import MediaPipeFaceLandmarker


def default_face_settings() -> dict[str, bool]:
	return {
		"face_detection_enabled": False,
		"face_quality_enabled": False,
		"face_identity_enabled": False,
	}


def allow_identity_checks(settings: dict[str, Any] | None) -> bool:
	if not settings:
		return False
	return bool(settings.get("face_identity_enabled", False))


__all__ = [
    "OpenCVFaceDetector",
    "MediaPipeFaceLandmarker",
    "default_face_settings",
    "allow_identity_checks",
]
