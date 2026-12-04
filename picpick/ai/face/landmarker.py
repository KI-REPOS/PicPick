from __future__ import annotations

import hashlib
import importlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from picpick.ai.model_paths import model_file_names, shared_model_roots
from picpick.ai.registry import get_model_manifest


MODEL_ID = "mediapipe_face_landmarker"


class MediaPipeFaceLandmarker:
    """Lazy MediaPipe face evidence adapter; only uses a human-verified local asset."""

    def __init__(self, *, model_root: str | Path | None = None) -> None:
        self.manifest = get_model_manifest(MODEL_ID)
        self.model_root = (
            Path(model_root).expanduser().resolve()
            if model_root is not None
            else shared_model_roots()[0]
        )
        self.model_path, self.verified_manifest = self._verified_asset()
        self._task: Any = None
        self._mediapipe: Any = None

    def _verified_asset(self) -> tuple[Path, dict[str, Any]]:
        model_dir = self.model_root / MODEL_ID
        manifest_path = model_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Verified MediaPipe model manifest is not installed: {manifest_path}"
            )
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if payload.get("id") != MODEL_ID:
            raise ValueError(f"Local model manifest does not describe '{MODEL_ID}'")
        if payload.get("install_state") not in {"verified", "downloaded_verified"}:
            raise RuntimeError(
                "MediaPipe model checksum has not been human-verified; model loading is disabled"
            )
        checksum = payload.get("checksum_sha256")
        if not isinstance(checksum, str) or len(checksum) != 64:
            raise RuntimeError("MediaPipe model manifest has no verified SHA-256")
        file_names = model_file_names(MODEL_ID, self.manifest)
        if len(file_names) != 1:
            raise RuntimeError("MediaPipe model manifest must declare one model asset")
        configured_path = payload.get("local_path")
        model_path = (
            Path(configured_path).expanduser()
            if isinstance(configured_path, str) and configured_path
            else model_dir / file_names[0]
        )
        if not model_path.is_absolute():
            model_path = model_dir / model_path
        model_path = model_path.resolve()
        if model_path.parent != model_dir.resolve() or model_path.name != file_names[0]:
            raise ValueError(f"MediaPipe model path is outside its registered directory: {model_path}")
        if not model_path.is_file():
            raise FileNotFoundError(f"MediaPipe model asset does not exist: {model_path}")
        digest = hashlib.sha256()
        with model_path.open("rb") as model_file:
            for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest().lower() != checksum.lower():
            raise ValueError("MediaPipe model asset does not match its verified SHA-256")
        registry_checksum = self.manifest.get("checksum_sha256")
        if registry_checksum is not None and checksum.lower() != str(registry_checksum).lower():
            raise ValueError("MediaPipe model asset does not match the registry SHA-256")
        return model_path, {**self.manifest, **payload}

    def _get_task(self) -> Any:
        if self._task is not None:
            return self._task
        mp = self._get_mediapipe()
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        self._task = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        return self._task

    def _get_mediapipe(self) -> Any:
        if self._mediapipe is not None:
            return self._mediapipe
        try:
            self._mediapipe = importlib.import_module("mediapipe")
        except ImportError as exc:
            raise RuntimeError(
                "MediaPipe is not installed; install the optional face dependency after approval"
            ) from exc
        return self._mediapipe

    def analyze(self, payload: str | Path) -> dict[str, Any]:
        with Image.open(payload) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            rgb = np.asarray(image, dtype=np.uint8)
        mp = self._get_mediapipe()
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._get_task().detect(mp_image)
        return {
            "status": "ok",
            "faces": _faces_from_result(result, image_width=rgb.shape[1], image_height=rgb.shape[0]),
            "model_id": MODEL_ID,
            "model_version": self.verified_manifest.get("version"),
            "provisional": True,
            "commercial_use_status": self.verified_manifest.get(
                "commercial_use_status", "unverified"
            ),
        }

    def close(self) -> None:
        if self._task is not None:
            self._task.close()
            self._task = None


def _faces_from_result(
    result: Any,
    *,
    image_width: int,
    image_height: int,
) -> list[dict[str, Any]]:
    landmarks_by_face = getattr(result, "face_landmarks", None) or []
    blendshapes_by_face = getattr(result, "face_blendshapes", None) or []
    matrices_by_face = getattr(result, "facial_transformation_matrixes", None) or []
    faces: list[dict[str, Any]] = []
    for index, landmarks in enumerate(landmarks_by_face):
        if not landmarks:
            continue
        x_values = [float(point.x) for point in landmarks]
        y_values = [float(point.y) for point in landmarks]
        left = _clamp01(min(x_values))
        top = _clamp01(min(y_values))
        right = _clamp01(max(x_values))
        bottom = _clamp01(max(y_values))
        if right <= left or bottom <= top:
            continue
        blendshapes = _blendshape_scores(
            blendshapes_by_face[index] if index < len(blendshapes_by_face) else []
        )
        left_blink = blendshapes.get("eyeBlinkLeft")
        right_blink = blendshapes.get("eyeBlinkRight")
        blink_values = [value for value in (left_blink, right_blink) if value is not None]
        blink = max(blink_values) if blink_values else None
        smiles = [
            blendshapes[key]
            for key in ("mouthSmileLeft", "mouthSmileRight")
            if blendshapes.get(key) is not None
        ]
        smile = sum(smiles) / len(smiles) if smiles else None
        pose = _pose_angles(
            matrices_by_face[index] if index < len(matrices_by_face) else None
        )
        faces.append(
            {
                "b": [round(left, 4), round(top, 4), round(right, 4), round(bottom, 4)],
                "px": round(min((right - left) * image_width, (bottom - top) * image_height), 1),
                "sharp": None,
                "smile": None if smile is None else round(smile, 4),
                "smiling": None if smile is None else smile >= 0.5,
                "blink": None if blink is None else round(blink, 4),
                "gaze": None,
                "pitch": pose.get("pitch"),
                "yaw": pose.get("yaw"),
                "emotion": None,
                "evidence": {
                    "detector": MODEL_ID,
                    "blendshapes": {key: round(value, 4) for key, value in blendshapes.items()},
                    "gaze_available": False,
                    "identity_inferred": False,
                    "provisional": True,
                },
            }
        )
    return faces


def _blendshape_scores(categories: Any) -> dict[str, float]:
    scores: dict[str, float] = {}
    for category in categories:
        name = getattr(category, "category_name", None)
        score = getattr(category, "score", None)
        if isinstance(name, str) and isinstance(score, (int, float)):
            scores[name] = _clamp01(float(score))
    return scores


def _pose_angles(matrix: Any) -> dict[str, float | None]:
    if matrix is None:
        return {"pitch": None, "yaw": None}
    values = np.asarray(matrix, dtype=np.float64)
    if values.shape != (4, 4):
        return {"pitch": None, "yaw": None}
    pitch = math.atan2(float(values[2, 1]), float(values[2, 2]))
    yaw = math.atan2(
        -float(values[2, 0]),
        math.sqrt(float(values[0, 0]) ** 2 + float(values[1, 0]) ** 2),
    )
    return {
        "pitch": round(math.degrees(pitch), 2),
        "yaw": round(math.degrees(yaw), 2),
    }


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


__all__ = ["MediaPipeFaceLandmarker"]
