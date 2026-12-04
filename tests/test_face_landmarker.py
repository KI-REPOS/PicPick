from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from picpick.ai.face.landmarker import MediaPipeFaceLandmarker, _faces_from_result


def test_face_landmarker_maps_per_face_evidence_and_leaves_gaze_unavailable() -> None:
    points = [
        SimpleNamespace(x=0.1, y=0.2),
        SimpleNamespace(x=0.5, y=0.8),
    ]
    blendshapes = [
        SimpleNamespace(category_name="eyeBlinkLeft", score=0.2),
        SimpleNamespace(category_name="eyeBlinkRight", score=0.6),
        SimpleNamespace(category_name="mouthSmileLeft", score=0.7),
        SimpleNamespace(category_name="mouthSmileRight", score=0.5),
    ]
    matrix = np.eye(4, dtype=np.float64)
    matrix[2, 0] = -0.5
    matrix[0, 0] = np.cos(np.radians(30))
    result = SimpleNamespace(
        face_landmarks=[points],
        face_blendshapes=[blendshapes],
        facial_transformation_matrixes=[matrix],
    )

    faces = _faces_from_result(result, image_width=1000, image_height=500)

    assert len(faces) == 1
    face = faces[0]
    assert face["b"] == [0.1, 0.2, 0.5, 0.8]
    assert face["px"] == 300.0
    assert face["blink"] == 0.6
    assert face["smile"] == 0.6
    assert face["gaze"] is None
    assert face["yaw"] == pytest.approx(30.0, abs=0.1)
    assert face["evidence"]["identity_inferred"] is False


def test_landmarker_rejects_downloaded_but_unverified_asset(tmp_path: Path) -> None:
    model_dir = tmp_path / "mediapipe_face_landmarker"
    model_dir.mkdir()
    model_path = model_dir / "face_landmarker.task"
    model_path.write_bytes(b"test model")
    (model_dir / "manifest.json").write_text(
        json.dumps(
            {
                "id": "mediapipe_face_landmarker",
                "local_path": str(model_path),
                "checksum_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
                "install_state": "downloaded_unverified",
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="human-verified"):
        MediaPipeFaceLandmarker(model_root=tmp_path)


def test_landmarker_accepts_only_checksum_matching_verified_manifest(tmp_path: Path) -> None:
    model_dir = tmp_path / "mediapipe_face_landmarker"
    model_dir.mkdir()
    model_path = model_dir / "face_landmarker.task"
    model_path.write_bytes(b"verified test model")
    (model_dir / "manifest.json").write_text(
        json.dumps(
            {
                "id": "mediapipe_face_landmarker",
                "local_path": str(model_path),
                "checksum_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
                "install_state": "downloaded_verified",
                "commercial_use_status": "unverified",
            }
        ),
        encoding="utf-8",
    )

    landmarker = MediaPipeFaceLandmarker(model_root=tmp_path)

    assert landmarker.model_path == model_path
    assert landmarker.verified_manifest["commercial_use_status"] == "unverified"
