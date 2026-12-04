"""Resolve shared model weights without copying them into each project cache."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence


_SOURCE_ROOT = Path(__file__).resolve().parents[2]
_MODEL_FILES = {
    "openclip_vit_l_14": ("open_clip_model.safetensors",),
    "opencv_haar_face": (
        "haarcascade_frontalface_alt2.xml",
        "haarcascade_smile.xml",
    ),
    "aesthetic_head": ("improved-aesthetic-predictor.pth",),
    "opencv_face_detection_yunet": ("face_detection_yunet_2023mar.onnx",),
    "opencv_face_recognition_sface": ("face_recognition_sface_2021dec.onnx",),
    "mediapipe_face_landmarker": ("face_landmarker.task",),
}


def default_model_root() -> Path:
    if sys.platform == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            return Path(local_app_data).expanduser() / "PicPick" / "models"
    return Path.home() / ".local" / "share" / "PicPick" / "models"


def shared_model_roots() -> tuple[Path, ...]:
    roots: list[Path] = []

    override = os.environ.get("PICPICK_MODEL_ROOT")
    if override:
        roots.append(Path(override).expanduser().resolve())

    roots.extend(
        (
            default_model_root().expanduser().resolve(),
            _SOURCE_ROOT / "models",
            _SOURCE_ROOT / "_picpick" / "models",
        )
    )
    return tuple(dict.fromkeys(root.resolve() for root in roots))


def model_file_names(model_id: str, manifest: Mapping[str, Any]) -> tuple[str, ...]:
    configured = manifest.get("file_names")
    if isinstance(configured, Sequence) and not isinstance(configured, (str, bytes)):
        names = tuple(str(name) for name in configured if str(name))
        if names:
            return names
    local_path = manifest.get("local_path")
    if isinstance(local_path, str) and local_path.strip():
        return (Path(local_path).name,)
    return _MODEL_FILES.get(model_id, ())


def resolve_model_file(
    model_id: str,
    file_name: str,
    *,
    explicit_path: str | Path | None = None,
    shared_model_root: str | Path | None = None,
    project_cache_path: str | Path | None = None,
    min_size_bytes: int = 1001,
) -> Path | None:
    if min_size_bytes < 0:
        raise ValueError("min_size_bytes must be non-negative")
    candidates: list[Path] = []
    if explicit_path is not None:
        explicit = Path(explicit_path).expanduser().resolve()
        candidates.append(explicit / file_name if explicit.is_dir() else explicit)
    if shared_model_root is not None:
        candidates.append(Path(shared_model_root).expanduser().resolve() / model_id / file_name)

    override = os.environ.get("PICPICK_MODEL_ROOT")
    if override:
        candidates.append(Path(override).expanduser().resolve() / model_id / file_name)

    default_root = default_model_root().expanduser().resolve()
    candidates.append(default_root / model_id / file_name)
    if project_cache_path:
        project_cache = Path(project_cache_path).expanduser().resolve()
        candidates.append(project_cache / "models" / model_id / file_name)
    candidates.extend(
        root / model_id / file_name
        for root in (
            _SOURCE_ROOT / "models",
            _SOURCE_ROOT / "_picpick" / "models",
        )
    )

    for candidate in dict.fromkeys(candidates):
        if candidate.is_file() and candidate.stat().st_size >= min_size_bytes:
            return candidate
    return None


__all__ = [
    "default_model_root",
    "model_file_names",
    "resolve_model_file",
    "shared_model_roots",
]
