from __future__ import annotations

import hashlib
import importlib
import json
import logging
import math
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np

from picpick.ai.model_paths import model_file_names, shared_model_roots
from picpick.ai.registry import get_model_manifest

DETECTOR_MODEL_ID = "opencv_face_detection_yunet"
IDENTITY_MODEL_ID = "opencv_face_recognition_sface"
IDENTITY_PREPROCESSING_VERSION = "yunet-sface-aligncrop-v1"
logger = logging.getLogger(__name__)


def _verified_model_asset(model_id: str, model_root: Path) -> tuple[Path, dict[str, Any]]:
    manifest = get_model_manifest(model_id)
    model_dir = model_root / model_id
    manifest_path = model_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Verified face model manifest is not installed: {manifest_path}")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if payload.get("id") != model_id:
        raise ValueError(f"Local model manifest does not describe '{model_id}'")
    if payload.get("install_state") not in {"verified", "downloaded_verified"}:
        raise RuntimeError(f"Face model '{model_id}' has not been checksum-verified; loading is disabled")
    checksum = payload.get("checksum_sha256")
    if not isinstance(checksum, str) or len(checksum) != 64:
        raise RuntimeError(f"Face model '{model_id}' has no verified SHA-256")
    file_names = model_file_names(model_id, manifest)
    if len(file_names) != 1:
        raise RuntimeError(f"Face model '{model_id}' must declare exactly one model asset")
    configured_path = payload.get("local_path")
    model_path = Path(configured_path).expanduser() if isinstance(configured_path, str) and configured_path else model_dir / file_names[0]
    if not model_path.is_absolute():
        model_path = model_dir / model_path
    model_path = model_path.resolve()
    if model_path.parent != model_dir.resolve() or model_path.name != file_names[0]:
        raise ValueError(f"Face model path is outside its registered directory: {model_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Face model asset does not exist: {model_path}")
    digest = hashlib.sha256()
    with model_path.open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)
    actual_checksum = digest.hexdigest()
    if actual_checksum.lower() != checksum.lower():
        raise ValueError(f"Face model '{model_id}' does not match its verified SHA-256")
    expected_checksum = manifest.get("checksum_sha256")
    if expected_checksum is not None and actual_checksum.lower() != str(expected_checksum).lower():
        raise ValueError(f"Face model '{model_id}' does not match the registry SHA-256")
    if urlparse(str(manifest.get("source_uri") or "")).scheme.lower() != "https":
        raise ValueError(f"Face model '{model_id}' has no verified HTTPS source")
    return model_path, {**manifest, **payload}


def merge_face_quality(
    faces: list[dict[str, Any]],
    quality_faces: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    quality_keys = ("sharp", "smile", "smiling", "blink", "gaze", "pitch", "yaw", "emotion")
    matches: list[tuple[float, int, int]] = []
    for face_index, face in enumerate(faces):
        box = face.get("b")
        if not isinstance(box, list) or len(box) != 4:
            continue
        left, top, right, bottom = (float(value) for value in box)
        area = max(0.0, right - left) * max(0.0, bottom - top)
        if area <= 0:
            continue
        for quality_index, quality_face in enumerate(quality_faces):
            quality_box = quality_face.get("b")
            if not isinstance(quality_box, list) or len(quality_box) != 4:
                continue
            q_left, q_top, q_right, q_bottom = (float(value) for value in quality_box)
            intersection = max(0.0, min(right, q_right) - max(left, q_left)) * max(
                0.0, min(bottom, q_bottom) - max(top, q_top)
            )
            quality_area = max(0.0, q_right - q_left) * max(0.0, q_bottom - q_top)
            union = area + quality_area - intersection
            overlap = intersection / union if union > 0 else 0.0
            if overlap >= 0.1:
                matches.append((overlap, face_index, quality_index))

    used_faces: set[int] = set()
    used_quality: set[int] = set()
    for match in sorted(matches, reverse=True):
        overlap, face_index, quality_index = match
        if overlap < 0.1:
            continue
        if face_index in used_faces or quality_index in used_quality:
            continue
        face = faces[face_index]
        quality_face = quality_faces[quality_index]
        for key in quality_keys:
            if key in quality_face:
                face[key] = quality_face[key]
        existing_evidence = face.get("evidence")
        quality_evidence = quality_face.get("evidence")
        if isinstance(quality_evidence, dict):
            face["evidence"] = {
                **(existing_evidence if isinstance(existing_evidence, dict) else {}),
                "quality": quality_evidence,
            }
        used_faces.add(face_index)
        used_quality.add(quality_index)
    return faces


class OpenCVSFaceIdentityAnalyzer:
    def __init__(self, *, model_root: str | Path | None = None) -> None:
        root = Path(model_root).expanduser().resolve() if model_root is not None else shared_model_roots()[0]
        self.detector_path, self.detector_manifest = _verified_model_asset(DETECTOR_MODEL_ID, root)
        self.recognizer_path, self.recognizer_manifest = _verified_model_asset(IDENTITY_MODEL_ID, root)
        try:
            cv2 = importlib.import_module("cv2")
        except ImportError as exc:
            raise RuntimeError("OpenCV is required for local face identity matching") from exc
        self._cv2 = cv2
        self._detector = cv2.FaceDetectorYN_create(
            str(self.detector_path),
            "",
            (320, 320),
            0.9,
            0.3,
            5000,
        )
        self._recognizer = cv2.FaceRecognizerSF_create(str(self.recognizer_path), "")

    def analyze(self, payload: str | Path) -> dict[str, Any]:
        image_path = Path(payload)
        try:
            encoded = np.fromfile(str(image_path), dtype=np.uint8)
            image = self._cv2.imdecode(encoded, self._cv2.IMREAD_COLOR)
        except OSError as exc:
            logger.warning("Cannot read image for face identity analysis %s: %s", image_path, exc)
            return {"status": "skipped", "faces": [], "reason": str(exc)}
        if image is None:
            return {"status": "skipped", "faces": [], "reason": "OpenCV could not decode the image"}

        height, width = image.shape[:2]
        if width <= 0 or height <= 0:
            return {"status": "skipped", "faces": [], "reason": "Image has invalid dimensions"}
        self._detector.setInputSize((width, height))
        _, detections = self._detector.detect(image)
        faces: list[dict[str, Any]] = []
        identity_failures = 0
        if detections is None:
            return {"status": "ok", "faces": faces, "identity_failures": 0, "reason": None}

        for index, detection in enumerate(detections):
            x, y, box_width, box_height = (float(value) for value in detection[:4])
            if box_width <= 0 or box_height <= 0:
                logger.warning("YuNet returned an invalid face box for %s (face %d)", image_path, index)
                identity_failures += 1
                continue
            confidence = float(detection[14]) if len(detection) > 14 else None
            face_record: dict[str, Any] = {
                "b": [
                    round(max(0.0, x) / width, 4),
                    round(max(0.0, y) / height, 4),
                    round(min(float(width), x + box_width) / width, 4),
                    round(min(float(height), y + box_height) / height, 4),
                ],
                "px": round(min(box_width, box_height), 1),
                "detection_confidence": confidence,
            }
            try:
                aligned = self._recognizer.alignCrop(image, detection)
                feature = np.asarray(self._recognizer.feature(aligned), dtype=np.float32).reshape(-1)
            except self._cv2.error as exc:
                logger.warning("SFace could not align a detected face in %s (face %d): %s", image_path, index, exc)
                face_record["identity_error"] = "alignment_failed"
                faces.append(face_record)
                identity_failures += 1
                continue
            norm = float(np.linalg.norm(feature))
            if feature.size == 0 or not np.isfinite(feature).all() or not math.isfinite(norm) or norm <= 0:
                logger.warning("SFace returned an invalid embedding for %s (face %d)", image_path, index)
                face_record["identity_error"] = "invalid_embedding"
                faces.append(face_record)
                identity_failures += 1
                continue
            feature /= norm
            faces.append(
                {
                    **face_record,
                    "embedding": feature.tolist(),
                    "identity_model_id": IDENTITY_MODEL_ID,
                    "embedding_preprocessing_version": IDENTITY_PREPROCESSING_VERSION,
                }
            )
        return {
            "status": "ok",
            "faces": faces,
            "identity_failures": identity_failures,
            "reason": None,
        }


__all__ = [
    "DETECTOR_MODEL_ID",
    "IDENTITY_MODEL_ID",
    "IDENTITY_PREPROCESSING_VERSION",
    "OpenCVSFaceIdentityAnalyzer",
    "merge_face_quality",
]
