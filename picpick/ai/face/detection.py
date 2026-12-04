from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
from picpick.ai.model_paths import shared_model_roots

logger = logging.getLogger(__name__)


def _clamp01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


class OpenCVFaceDetector:
    def __init__(self, cache_dir: str | Path | None = None) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self._face_detector = None
        self._smile_detector = None

    def _download_cascade(self, file_name: str) -> Path:
        candidates = [
            root / "opencv_haar_face" / file_name
            for root in shared_model_roots()
        ]
        if self.cache_dir is not None:
            candidates.append(self.cache_dir / file_name)
        for candidate in candidates:
            if candidate.is_file() and candidate.stat().st_size > 1000:
                return candidate

        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError("cv2 is not installed") from exc
        bundled = Path(cv2.data.haarcascades) / file_name
        if bundled.is_file() and bundled.stat().st_size > 1000:
            return bundled
        raise FileNotFoundError(
            f"OpenCV cascade {file_name} is unavailable locally; model downloads require explicit approval"
        )

    def _load_detectors(self, *, include_quality: bool) -> None:
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError("cv2 is not installed") from exc

        if self._face_detector is None:
            face_path = self._download_cascade("haarcascade_frontalface_alt2.xml")
            self._face_detector = cv2.CascadeClassifier(str(face_path))
        if include_quality and self._smile_detector is None:
            smile_path = self._download_cascade("haarcascade_smile.xml")
            self._smile_detector = cv2.CascadeClassifier(str(smile_path))

    def analyze(self, payload: str | Path, *, include_quality: bool = True) -> dict[str, Any]:
        try:
            import cv2
        except ImportError:
            return {
                "status": "unavailable",
                "faces": [],
                "reason": "cv2 is not installed",
            }

        self._load_detectors(include_quality=include_quality)
        image_path = Path(payload)
        try:
            encoded = np.fromfile(str(image_path), dtype=np.uint8)
            image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("decoder returned no image")
        except (OSError, ValueError) as exc:
            logger.warning("Could not decode %s for face analysis: %s", image_path, exc)
            return {"status": "skipped", "faces": [], "reason": str(exc)}

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        detections = self._face_detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(24, 24),
        )
        height, width = gray.shape
        faces: list[dict[str, Any]] = []
        for x, y, box_width, box_height in detections:
            face_size = float(min(box_width, box_height))
            face_gray = gray[y : y + box_height, x : x + box_width]
            sharpness = None
            if include_quality and face_gray.size:
                laplacian = cv2.Laplacian(face_gray, cv2.CV_32F)
                sharpness = _clamp01(float(math.log1p(laplacian.var())) / 5.0)

            smile = None
            if include_quality and self._smile_detector is not None and face_gray.size:
                smile_roi = face_gray[max(0, box_height // 2) :, 0:box_width]
                try:
                    smile_height, smile_width = smile_roi.shape
                    if smile_width >= 16 and smile_height >= 8:
                        smile_matches = self._smile_detector.detectMultiScale(
                            smile_roi,
                            scaleFactor=1.1,
                            minNeighbors=5,
                            minSize=(8, 8),
                        )
                        if len(smile_matches):
                            smile = _clamp01(0.65 + 0.35 * min(1.0, len(smile_matches) / 2.0))
                except cv2.error as exc:
                    logger.warning("Smile cascade was skipped for an image face: %s", exc)

            faces.append(
                {
                    "b": [
                        round(x / width, 4),
                        round(y / height, 4),
                        round((x + box_width) / width, 4),
                        round((y + box_height) / height, 4),
                    ],
                    "px": round(face_size, 1),
                    "sharp": None if sharpness is None else round(sharpness, 4),
                    "smile": None if smile is None else round(smile, 4),
                    "smiling": None if not include_quality else bool(smile is not None and smile >= 0.65),
                    "blink": None,
                    "gaze": None,
                    "pitch": None,
                    "yaw": None,
                    "emotion": (
                        None
                        if not include_quality
                        else "smiling" if smile is not None and smile >= 0.65 else "neutral_or_unknown"
                    ),
                    "evidence": {
                        "detector": "opencv-haar-frontalface-alt2",
                        "smile_detector": "opencv-haar-smile" if self._smile_detector is not None else None,
                        "identity_inferred": False,
                    },
                }
            )

        return {"status": "ok", "faces": faces, "reason": None}


__all__ = ["OpenCVFaceDetector"]
