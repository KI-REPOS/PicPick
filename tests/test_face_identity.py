from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from picpick.ai.face.identity import (
    DETECTOR_MODEL_ID,
    IDENTITY_MODEL_ID,
    OpenCVSFaceIdentityAnalyzer,
    _verified_model_asset,
    merge_face_quality,
)
from picpick.ai.registry import get_model_manifest
from picpick.api.app import create_app
from picpick.core.face_identity.clustering import (
    cluster_face_embeddings,
    cluster_face_embeddings_complete_link,
)
from picpick.core.face_identity.service import (
    FaceIdentityService,
    _conservative_bulk_merge_groups,
    _centroid_bulk_merge_groups,
)
from picpick.core.ingestion.scanner import LibraryScanner
from picpick.database.project_manifest import create_project_manifest
from picpick.database.repositories.intelligence import IntelligenceRepository
from picpick.database.writer import shutdown_writer
from picpick.scoring import CURRENT_SCORING_REVISION
from picpick.workers.stages import FaceStageHandler, PreprocessStageHandler


def test_face_embedding_groups_are_deterministic_and_validate_vectors() -> None:
    groups = cluster_face_embeddings(
        [
            (3, [0.0, 1.0]),
            (1, [1.0, 0.0]),
            (2, [0.99, 0.1]),
            (4, [-1.0, 0.0]),
        ]
    )

    assert [[face_id for face_id, _ in group] for group in groups] == [[1, 2], [3], [4]]
    assert groups[0][0] == (1, None)
    assert groups[0][1][1] == pytest.approx(0.9949, abs=0.001)
    with pytest.raises(ValueError, match="inconsistent dimensions"):
        cluster_face_embeddings([(1, [1.0]), (2, [1.0, 0.0])])
    with pytest.raises(ValueError, match="zero-length"):
        cluster_face_embeddings([(1, [0.0, 0.0])])


def test_complete_link_clustering_blocks_centroid_chaining_and_ignores_input_order() -> None:
    angle_25 = np.deg2rad(25)
    angle_50 = np.deg2rad(50)
    embeddings = [
        (1, [1.0, 0.0]),
        (2, [float(np.cos(angle_25)), float(np.sin(angle_25))]),
        (3, [float(np.cos(angle_50)), float(np.sin(angle_50))]),
    ]

    clusters = cluster_face_embeddings_complete_link(
        embeddings,
        similarity_threshold=0.7,
    )
    shuffled = cluster_face_embeddings_complete_link(
        [embeddings[2], embeddings[0], embeddings[1]],
        similarity_threshold=0.7,
    )

    assert [[face_id for face_id, _ in group] for group in clusters] == [[1, 2], [3]]
    assert shuffled == clusters


def test_complete_link_keeps_faces_from_one_photo_in_separate_groups() -> None:
    groups = cluster_face_embeddings_complete_link(
        [
            (1, [1.0, 0.0]),
            (2, [0.99, 0.1]),
            (3, [0.8, 0.6]),
        ],
        similarity_threshold=0.7,
        image_ids={1: 10, 2: 20, 3: 10},
    )

    assert [[face_id for face_id, _ in group] for group in groups] == [[1, 2], [3]]


def test_conservative_bulk_merging_checks_all_cross_faces_and_source_photos() -> None:
    vectors = [
        [1.0, 0.0],
        [float(np.cos(np.deg2rad(20))), float(np.sin(np.deg2rad(20)))],
        [float(np.cos(np.deg2rad(40))), float(np.sin(np.deg2rad(40)))],
        [0.0, 1.0],
    ]
    groups = [
        {
            "group_id": face_id,
            "faces": [
                {"face_id": face_id, "image_id": image_id, "embedding": vector}
            ],
        }
        for face_id, image_id, vector in zip(
            (1, 2, 3, 4),
            (10, 20, 30, 10),
            vectors,
        )
    ]

    merged = _conservative_bulk_merge_groups(groups, 0.9)

    face_groups = [
        sorted(face["face_id"] for face in group["faces"])
        for group in merged
    ]
    assert len(face_groups) == 3
    assert sum(len(group) == 2 for group in face_groups) == 1
    assert not any({1, 4}.issubset(group) for group in face_groups)
    assert not any({1, 2, 3}.issubset(group) for group in face_groups)


def test_group_centroid_bulk_merging_keeps_groups_intact_and_uses_centroid_similarity() -> None:
    groups = [
        {
            "group_id": 10,
            "faces": [
                {"face_id": 1, "image_id": 1, "embedding": [1.0, 0.0]},
                {"face_id": 2, "image_id": 2, "embedding": [0.8, 0.6]},
            ],
        },
        {
            "group_id": 20,
            "faces": [
                {"face_id": 3, "image_id": 3, "embedding": [0.99, 0.1]},
            ],
        },
    ]

    merged = _centroid_bulk_merge_groups(groups, 0.9)
    conservative = _conservative_bulk_merge_groups(groups, 0.9)

    assert len(merged) == 1
    assert sorted(face["face_id"] for face in merged[0]["faces"]) == [1, 2, 3]
    assert len(conservative) == 2


def test_identity_analyzer_loads_only_verified_assets_and_normalizes_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_dir = tmp_path / IDENTITY_MODEL_ID
    model_dir.mkdir()
    model_path = model_dir / "face_recognition_sface_2021dec.onnx"
    model_path.write_bytes(b"test model")
    manifest_path = model_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "id": IDENTITY_MODEL_ID,
                "local_path": str(model_path),
                "checksum_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
                "install_state": "downloaded_unverified",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="checksum-verified"):
        _verified_model_asset(IDENTITY_MODEL_ID, tmp_path)

    detector_model_path = tmp_path / "detector.onnx"
    detector_model_path.write_bytes(b"detector model")
    recognizer_model_path = tmp_path / "recognizer.onnx"
    recognizer_model_path.write_bytes(b"recognizer model")

    def verified_asset(model_id: str, _model_root: Path) -> tuple[Path, dict[str, object]]:
        path = detector_model_path if model_id == DETECTOR_MODEL_ID else recognizer_model_path
        return path, {"id": model_id, "version": "test", "install_state": "downloaded_verified"}

    class FakeDetector:
        def setInputSize(self, _size: tuple[int, int]) -> None:
            return None

        def detect(self, _image: np.ndarray) -> tuple[bool, np.ndarray]:
            row = np.asarray([[10, 20, 30, 40, 12, 22, 18, 22, 15, 28, 10, 35, 20, 35, 0.95]], dtype=np.float32)
            return True, row

    class FakeRecognizer:
        def alignCrop(self, image: np.ndarray, _detection: np.ndarray) -> np.ndarray:
            return image

        def feature(self, _aligned: np.ndarray) -> np.ndarray:
            return np.asarray([[3.0, 4.0]], dtype=np.float32)

    fake_cv2 = SimpleNamespace(
        FaceDetectorYN_create=lambda *_args: FakeDetector(),
        FaceRecognizerSF_create=lambda *_args: FakeRecognizer(),
        imdecode=lambda _data, _mode: np.zeros((100, 200, 3), dtype=np.uint8),
        IMREAD_COLOR=1,
        error=RuntimeError,
    )
    monkeypatch.setattr("picpick.ai.face.identity._verified_model_asset", verified_asset)
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    image_path = tmp_path / "unicode-image.jpg"
    image_path.write_bytes(b"encoded image")

    result = OpenCVSFaceIdentityAnalyzer(model_root=tmp_path).analyze(image_path)

    assert result["status"] == "ok"
    assert result["identity_failures"] == 0
    face = result["faces"][0]
    assert face["b"] == [0.05, 0.2, 0.2, 0.6]
    assert face["detection_confidence"] == pytest.approx(0.95)
    assert face["embedding"] == pytest.approx([0.6, 0.8])
    assert face["identity_model_id"] == IDENTITY_MODEL_ID


def test_face_quality_merge_uses_one_to_one_box_matches() -> None:
    faces = [
        {"b": [0.1, 0.1, 0.5, 0.5], "embedding": [1.0]},
        {"b": [0.55, 0.1, 0.95, 0.5], "embedding": [0.0]},
    ]
    quality_faces = [
        {"b": [0.12, 0.12, 0.48, 0.48], "blink": 0.4, "evidence": {"model": "quality"}},
    ]

    merged = merge_face_quality(faces, quality_faces)

    assert merged[0]["blink"] == 0.4
    assert "blink" not in merged[1]
    assert merged[0]["evidence"]["quality"]["model"] == "quality"
    assert merged[0]["embedding"] == [1.0]


def test_face_identity_persistence_is_opt_in_and_preserves_user_decisions(tmp_path: Path) -> None:
    root = tmp_path / "library"
    root.mkdir()
    Image.new("RGB", (48, 48), (100, 120, 140)).save(root / "one.jpg")
    Image.new("RGB", (48, 48), (110, 125, 135)).save(root / "two.jpg")
    project = create_project_manifest(root)
    db_path = project.cache_path / "picpick.db"
    LibraryScanner(db_path).scan(root, project.id)
    repository = IntelligenceRepository(db_path)
    repository.ensure_model_registered(get_model_manifest("opencv_haar_face"), local_path="opencv")
    repository.ensure_model_registered(
        get_model_manifest(IDENTITY_MODEL_ID),
        local_path="verified-test-model.onnx",
    )
    repository.ensure_model_registered(
        get_model_manifest(DETECTOR_MODEL_ID),
        local_path="verified-test-model.onnx",
    )
    with sqlite3.connect(db_path) as conn:
        image_ids = [int(row[0]) for row in conn.execute("SELECT id FROM images ORDER BY id")]
        conn.execute(
            "INSERT INTO current_decisions(image_id, decision, source, updated_at) VALUES (?, 'pick', 'user', '2026-01-01T00:00:00Z')",
            (image_ids[0],),
        )
        conn.execute(
            "INSERT INTO user_feedback(image_id, feedback_type, value_json, source, created_at) VALUES (?, 'pick', '1', 'user', '2026-01-01T00:00:00Z')",
            (image_ids[0],),
        )
        conn.commit()
    service = FaceIdentityService(db_path)
    service.set_settings(
        project.id,
        face_detection_enabled=True,
        face_quality_enabled=False,
        face_identity_enabled=True,
    )
    repository.replace_face_detections(
        project.id,
        {
            image_ids[0]: [
                {
                    "b": [0.1, 0.1, 0.5, 0.5],
                    "px": 30,
                    "embedding": [1.0, 0.0],
                    "identity_model_id": IDENTITY_MODEL_ID,
                    "embedding_preprocessing_version": "test-aligncrop-v1",
                }
            ],
            image_ids[1]: [
                {
                    "b": [0.1, 0.1, 0.5, 0.5],
                    "px": 30,
                    "embedding": [0.99, 0.1],
                    "identity_model_id": IDENTITY_MODEL_ID,
                    "embedding_preprocessing_version": "test-aligncrop-v1",
                }
            ],
        },
        detector_model_id=DETECTOR_MODEL_ID,
    )

    assert service.assign_project_faces(project.id) == 1
    groups = service.face_groups(project.id)
    assert len(groups) == 1
    assert groups[0]["label"] == "Face 001"
    assert groups[0]["image_count"] == 2
    assert groups[0]["thumbnail_face_bbox"] == [0.1, 0.1, 0.5, 0.5]
    first_page = service.face_group_images(
        project.id,
        groups[0]["person_id"],
        offset=0,
        limit=1,
    )
    second_page = service.face_group_images(
        project.id,
        groups[0]["person_id"],
        offset=1,
        limit=1,
    )
    assert first_page is not None and second_page is not None
    assert first_page["total"] == 2 and first_page["has_more"] is True
    assert second_page["total"] == 2 and second_page["has_more"] is False
    assert [first_page["images"][0]["id"], second_page["images"][0]["id"]] == image_ids
    assert first_page["images"][0]["face_boxes"] == [[0.1, 0.1, 0.5, 0.5]]
    with sqlite3.connect(db_path) as conn:
        stored = conn.execute(
            "SELECT embedding, embedding_dimension, embedding_dtype, embedding_preprocessing_version, quality_json FROM faces ORDER BY id"
        ).fetchall()
        decisions = conn.execute("SELECT image_id, decision FROM current_decisions").fetchall()
        feedback_count = int(conn.execute("SELECT COUNT(*) FROM user_feedback").fetchone()[0])
    assert all(len(row[0]) == 8 and row[1] == 2 and row[2] == "float32" for row in stored)
    assert all(row[3] == "test-aligncrop-v1" for row in stored)
    assert all("embedding" not in json.loads(row[4]) for row in stored)
    assert decisions == [(image_ids[0], "pick")]
    assert feedback_count == 1

    pair_summary = service.prepare_face_identity_review(project.id)
    assert pair_summary == {"total": 1, "labeled": 0, "remaining": 1}
    pairs = service.face_identity_review_pairs(project.id)
    assert len(pairs) == 1
    assert "similarity" not in pairs[0]
    assert "embedding" not in pairs[0]
    labeled_pair = service.label_face_identity_review_pair(project.id, pairs[0]["id"], "same")
    assert labeled_pair is not None and labeled_pair["label"] == "same"
    assert service.face_identity_review_summary(project.id) == {
        "total": 1,
        "labeled": 1,
        "remaining": 0,
    }
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM current_decisions").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM user_feedback").fetchone()[0] == 1

    service.set_settings(
        project.id,
        face_detection_enabled=True,
        face_quality_enabled=False,
        face_identity_enabled=False,
    )
    with sqlite3.connect(db_path) as conn:
        remaining_embeddings = int(conn.execute("SELECT COUNT(*) FROM faces WHERE embedding IS NOT NULL").fetchone()[0])
        remaining_people = int(conn.execute("SELECT COUNT(*) FROM people WHERE project_id=?", (project.id,)).fetchone()[0])
        remaining_pair_reviews = int(
            conn.execute("SELECT COUNT(*) FROM face_identity_pair_reviews WHERE project_id=?", (project.id,)).fetchone()[0]
        )
        decisions_after = conn.execute("SELECT image_id, decision FROM current_decisions").fetchall()
        feedback_after = int(conn.execute("SELECT COUNT(*) FROM user_feedback").fetchone()[0])
    assert remaining_embeddings == remaining_people == remaining_pair_reviews == 0
    assert decisions_after == decisions
    assert feedback_after == feedback_count
    with pytest.raises(PermissionError, match="disabled"):
        service.face_groups(project.id)
    shutdown_writer(db_path)


def test_face_stage_persists_identity_groups_only_when_enabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "library"
    root.mkdir()
    Image.new("RGB", (48, 48), (100, 120, 140)).save(root / "one.jpg")
    project = create_project_manifest(
        root,
        settings={
            "face_detection_enabled": True,
            "face_quality_enabled": False,
            "face_identity_enabled": True,
        },
    )
    db_path = project.cache_path / "picpick.db"
    LibraryScanner(db_path).scan(root, project.id)
    PreprocessStageHandler(str(db_path), str(project.cache_path)).run(
        project_id=project.id,
        root=str(root),
    )
    with sqlite3.connect(db_path) as conn:
        image_id = int(conn.execute("SELECT id FROM images LIMIT 1").fetchone()[0])

    detector_path = tmp_path / "yunet.onnx"
    recognizer_path = tmp_path / "sface.onnx"
    detector_path.write_bytes(b"detector test model")
    recognizer_path.write_bytes(b"recognizer test model")

    class FakeIdentityAnalyzer:
        def __init__(self) -> None:
            self.detector_path = detector_path
            self.recognizer_path = recognizer_path
            self.detector_manifest = {
                **get_model_manifest(DETECTOR_MODEL_ID),
                "install_state": "downloaded_verified",
            }
            self.recognizer_manifest = {
                **get_model_manifest(IDENTITY_MODEL_ID),
                "install_state": "downloaded_verified",
            }

        def analyze(self, _path: str) -> dict[str, object]:
            return {
                "status": "ok",
                "identity_failures": 0,
                "faces": [
                    {
                        "b": [0.1, 0.1, 0.5, 0.5],
                        "px": 30,
                        "embedding": [1.0, 0.0],
                        "identity_model_id": IDENTITY_MODEL_ID,
                        "embedding_preprocessing_version": "test-aligncrop-v1",
                    }
                ],
            }

    monkeypatch.setattr(
        "picpick.workers.stages.OpenCVSFaceIdentityAnalyzer",
        FakeIdentityAnalyzer,
    )
    result = FaceStageHandler(str(db_path)).run(
        project_id=project.id,
        project_settings=project.settings,
    )

    assert result["status"] == "ok"
    assert result["identity_groups"] == 1
    with sqlite3.connect(db_path) as conn:
        face_count = int(conn.execute("SELECT COUNT(*) FROM faces WHERE embedding IS NOT NULL").fetchone()[0])
        group_count = int(conn.execute("SELECT COUNT(*) FROM people WHERE project_id=?", (project.id,)).fetchone()[0])
    assert face_count == group_count == 1
    shutdown_writer(db_path)


def test_face_settings_and_model_download_require_explicit_api_approval(tmp_path: Path) -> None:
    project = create_project_manifest(tmp_path / "library")
    app = create_app(
        project.cache_path / "picpick.db",
        project_id=project.id,
        cache_path=project.cache_path,
        start_job_worker=False,
    )
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        invalid = client.put(
            f"/api/v2/projects/{project.id}/face-settings",
            json={
                "face_detection_enabled": False,
                "face_quality_enabled": False,
                "face_identity_enabled": True,
            },
        )
        assert invalid.status_code == 422
        disabled = client.get(f"/api/v2/projects/{project.id}/face-groups")
        assert disabled.status_code == 409
        disabled_review = client.get(f"/api/v2/projects/{project.id}/face-identity-review")
        assert disabled_review.status_code == 409
        saved = client.put(
            f"/api/v2/projects/{project.id}/face-settings",
            json={
                "face_detection_enabled": True,
                "face_quality_enabled": False,
                "face_identity_enabled": True,
            },
        )
        assert saved.status_code == 200
        assert saved.json()["settings"]["face_identity_enabled"] is True
        groups = client.get(f"/api/v2/projects/{project.id}/face-groups")
        assert groups.status_code == 200 and groups.json() == []
        pair_status = client.get(f"/api/v2/projects/{project.id}/face-identity-review")
        assert pair_status.status_code == 200
        assert pair_status.json() == {"total": 0, "labeled": 0, "remaining": 0}
        no_embeddings = client.post(f"/api/v2/projects/{project.id}/face-identity-review/pairs")
        assert no_embeddings.status_code == 422
        denied = client.post(
            f"/api/v2/models/{IDENTITY_MODEL_ID}/install",
            json={"approved": False},
        )
        assert denied.status_code == 403
    shutdown_writer(project.cache_path / "picpick.db")


def test_face_group_images_api_pages_photos_with_group_specific_crops(tmp_path: Path) -> None:
    root = tmp_path / "library"
    root.mkdir()
    Image.new("RGB", (48, 48), (100, 120, 140)).save(root / "one.jpg")
    Image.new("RGB", (48, 48), (110, 125, 135)).save(root / "two.jpg")
    project = create_project_manifest(
        root,
        settings={
            "face_detection_enabled": True,
            "face_quality_enabled": False,
            "face_identity_enabled": True,
        },
    )
    db_path = project.cache_path / "picpick.db"
    LibraryScanner(db_path).scan(root, project.id)
    repository = IntelligenceRepository(db_path)
    repository.ensure_model_registered(
        get_model_manifest(DETECTOR_MODEL_ID),
        local_path="verified-test-model.onnx",
    )
    repository.ensure_model_registered(
        get_model_manifest(IDENTITY_MODEL_ID),
        local_path="verified-test-model.onnx",
    )
    with sqlite3.connect(db_path) as conn:
        image_ids = [int(row[0]) for row in conn.execute("SELECT id FROM images ORDER BY id")]
    repository.replace_face_detections(
        project.id,
        {
            image_ids[0]: [
                {
                    "b": [0.1, 0.1, 0.3, 0.3],
                    "px": 30,
                    "embedding": [1.0, 0.0],
                    "identity_model_id": IDENTITY_MODEL_ID,
                    "embedding_preprocessing_version": "test-aligncrop-v1",
                },
                {
                    "b": [0.6, 0.1, 0.8, 0.3],
                    "px": 30,
                    "embedding": [0.0, 1.0],
                    "identity_model_id": IDENTITY_MODEL_ID,
                    "embedding_preprocessing_version": "test-aligncrop-v1",
                },
            ],
            image_ids[1]: [
                {
                    "b": [0.1, 0.1, 0.3, 0.3],
                    "px": 30,
                    "embedding": [1.0, 0.0],
                    "identity_model_id": IDENTITY_MODEL_ID,
                    "embedding_preprocessing_version": "test-aligncrop-v1",
                }
            ],
        },
        detector_model_id=DETECTOR_MODEL_ID,
    )
    service = FaceIdentityService(db_path)
    assert service.assign_project_faces(project.id) == 2
    groups = service.face_groups(project.id)
    assert [group["image_count"] for group in groups] == [2, 1]
    with sqlite3.connect(db_path) as conn:
        moment_cursor = conn.execute(
            """INSERT INTO moments(
                   project_id,title,grouping_method,confidence,created_at
               ) VALUES (?, 'review', 'test', 1.0, '2026-01-01T00:00:00Z')""",
            (project.id,),
        )
        moment_id = int(moment_cursor.lastrowid)
        conn.execute(
            "INSERT INTO moment_images(moment_id,image_id,position) VALUES (?, ?, 0)",
            (moment_id, image_ids[0]),
        )
        conn.execute(
            """INSERT INTO image_scores(
                   image_id,profile_id,score_type,score,scope_type,scope_id,
                   components_json,flags_json,explanation_json,created_at
               ) VALUES (?, 'general', 'overall', 0.87, 'image', ?, '{}', '[]', ?, '2026-01-01T00:00:00Z')""",
            (
                image_ids[0],
                image_ids[0],
                json.dumps(
                    {
                        "scoring_revision": CURRENT_SCORING_REVISION,
                        "ranking_eligible": True,
                    }
                ),
            ),
        )
        conn.commit()
    repository.save_recommendations(
        "general",
        [],
        moment_recommendations={
            image_ids[0]: {
                "role": "primary",
                "rank": 1,
                "moment_id": moment_id,
                "score": 0.87,
            }
        },
    )

    app = create_app(
        db_path,
        project_id=project.id,
        cache_path=project.cache_path,
        start_job_worker=False,
    )
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        group_one = client.get(
            f"/api/v2/projects/{project.id}/face-groups/{groups[0]['person_id']}/images",
            params={"offset": 0, "limit": 1},
        )
        group_two = client.get(
            f"/api/v2/projects/{project.id}/face-groups/{groups[1]['person_id']}/images"
        )
        held = client.put(
            f"/api/v2/projects/{project.id}/images/{image_ids[0]}/decision",
            json={"decision": "hold"},
        )
        group_one_after_hold = client.get(
            f"/api/v2/projects/{project.id}/face-groups/{groups[0]['person_id']}/images",
            params={"offset": 0, "limit": 1},
        )
        group_two_after_hold = client.get(
            f"/api/v2/projects/{project.id}/face-groups/{groups[1]['person_id']}/images"
        )
        invalid_page = client.get(
            f"/api/v2/projects/{project.id}/face-groups/{groups[0]['person_id']}/images",
            params={"limit": 49},
        )
    assert group_one.status_code == group_two.status_code == 200
    first = group_one.json()
    second = group_two.json()
    assert first["total"] == 2 and first["has_more"] is True
    assert [image["id"] for image in first["images"]] == [image_ids[0]]
    assert [image["id"] for image in second["images"]] == [image_ids[0]]
    assert first["images"][0]["face_boxes"] == [[0.1, 0.1, 0.3, 0.3]]
    assert second["images"][0]["face_boxes"] == [[0.6, 0.1, 0.8, 0.3]]
    for group_response in (first, second):
        image = group_response["images"][0]
        assert image["overall_score"] == pytest.approx(0.87)
        assert image["recommendation_role"] == "primary"
        assert image["recommended"] is True
        assert image["recommendation_reason"]["moment_id"] == moment_id
    assert held.status_code == 200
    assert held.json() == {"image_id": image_ids[0], "decision": "hold"}
    assert group_one_after_hold.json()["images"][0]["decision"] == "hold"
    assert group_two_after_hold.json()["images"][0]["decision"] == "hold"
    assert invalid_page.status_code == 422
    shutdown_writer(db_path)


def test_face_pair_review_api_saves_labels_outside_photo_decisions(tmp_path: Path) -> None:
    root = tmp_path / "library"
    root.mkdir()
    Image.new("RGB", (48, 48), (100, 120, 140)).save(root / "one.jpg")
    Image.new("RGB", (48, 48), (110, 125, 135)).save(root / "two.jpg")
    project = create_project_manifest(
        root,
        settings={
            "face_detection_enabled": True,
            "face_quality_enabled": False,
            "face_identity_enabled": True,
        },
    )
    db_path = project.cache_path / "picpick.db"
    LibraryScanner(db_path).scan(root, project.id)
    repository = IntelligenceRepository(db_path)
    repository.ensure_model_registered(
        get_model_manifest(DETECTOR_MODEL_ID),
        local_path="verified-test-model.onnx",
    )
    repository.ensure_model_registered(
        get_model_manifest(IDENTITY_MODEL_ID),
        local_path="verified-test-model.onnx",
    )
    with sqlite3.connect(db_path) as conn:
        image_ids = [int(row[0]) for row in conn.execute("SELECT id FROM images ORDER BY id")]
    repository.replace_face_detections(
        project.id,
        {
            image_ids[0]: [
                {
                    "b": [0.1, 0.1, 0.5, 0.5],
                    "px": 30,
                    "embedding": [1.0, 0.0],
                    "identity_model_id": IDENTITY_MODEL_ID,
                    "embedding_preprocessing_version": "test-aligncrop-v1",
                },
                {
                    "b": [0.5, 0.1, 0.9, 0.5],
                    "px": 30,
                    "embedding": [0.0, 1.0],
                    "identity_model_id": IDENTITY_MODEL_ID,
                    "embedding_preprocessing_version": "test-aligncrop-v1",
                }
            ],
            image_ids[1]: [
                {
                    "b": [0.2, 0.2, 0.6, 0.6],
                    "px": 30,
                    "embedding": [0.99, 0.1],
                    "identity_model_id": IDENTITY_MODEL_ID,
                    "embedding_preprocessing_version": "test-aligncrop-v1",
                }
            ],
        },
        detector_model_id=DETECTOR_MODEL_ID,
    )
    app = create_app(
        db_path,
        project_id=project.id,
        cache_path=project.cache_path,
        start_job_worker=False,
    )

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        prepared = client.post(f"/api/v2/projects/{project.id}/face-identity-review/pairs")
        assert prepared.status_code == 200
        result = prepared.json()
        assert result["total"] == 3
        assert result["remaining"] == 3
        assert len(result["pairs"]) == 3
        assert any(pair["left_image_id"] == pair["right_image_id"] for pair in result["pairs"])
        incomplete = client.post(
            f"/api/v2/projects/{project.id}/face-identity-review/apply-calibration",
            json={"similarity_threshold": 0.5},
        )
        assert incomplete.status_code == 422
        with sqlite3.connect(db_path) as conn:
            pair_evidence = {
                int(row[0]): (int(row[1]), int(row[2]), float(row[3]))
                for row in conn.execute(
                    """SELECT id,left_image_id,right_image_id,similarity
                       FROM face_identity_pair_reviews"""
                )
            }
        for index, pair in enumerate(result["pairs"]):
            left_image, right_image, similarity = pair_evidence[pair["id"]]
            label = "different" if left_image == right_image or similarity < 0.5 else "same"
            labeled = client.put(
                f"/api/v2/projects/{project.id}/face-identity-review/pairs/{pair['id']}",
                json={"label": label},
            )
            assert labeled.status_code == 200
            assert "similarity" not in labeled.json()
            assert "embedding" not in labeled.json()
            if index == 0:
                summary = client.get(f"/api/v2/projects/{project.id}/face-identity-review")
                assert summary.json() == {"total": 3, "labeled": 1, "remaining": 2}

        calibration = client.get(
            f"/api/v2/projects/{project.id}/face-identity-review/calibration"
        )
        assert calibration.status_code == 200
        candidate = calibration.json()["pairwise_thresholds"]["zero_false_merge_in_sample"]
        assert candidate["false_merges"] == 0
        assert calibration.json()["pairwise_thresholds"]["tradeoff_sweep"]
        preview = client.post(
            f"/api/v2/projects/{project.id}/face-identity-review/preview-calibration",
            json={"similarity_threshold": candidate["threshold"]},
        )
        assert preview.status_code == 200
        assert preview.json()["writes_performed"] is False
        assert preview.json()["group_count"] == 2
        assert client.get(
            f"/api/v2/projects/{project.id}/face-identity-review/calibration"
        ).json()["active_grouping"] == calibration.json()["active_grouping"]
        applied = client.post(
            f"/api/v2/projects/{project.id}/face-identity-review/apply-calibration",
            json={"similarity_threshold": candidate["threshold"]},
        )
        assert applied.status_code == 200
        assert applied.json()["group_count"] == 2
        assert applied.json()["similarity_threshold"] == pytest.approx(candidate["threshold"])
        with sqlite3.connect(db_path) as conn:
            assert conn.execute("SELECT COUNT(*) FROM current_decisions").fetchone()[0] == 0
            assert conn.execute("SELECT COUNT(*) FROM user_feedback").fetchone()[0] == 0
    shutdown_writer(db_path)


def test_face_identity_calibration_requires_explicit_application(tmp_path: Path) -> None:
    root = tmp_path / "library"
    root.mkdir()
    for name, color in (
        ("one.jpg", (100, 120, 140)),
        ("two.jpg", (110, 125, 135)),
        ("three.jpg", (120, 130, 140)),
    ):
        Image.new("RGB", (48, 48), color).save(root / name)
    project = create_project_manifest(
        root,
        settings={
            "face_detection_enabled": True,
            "face_quality_enabled": False,
            "face_identity_enabled": True,
            "face_identity_grouping": None,
        },
    )
    db_path = project.cache_path / "picpick.db"
    LibraryScanner(db_path).scan(root, project.id)
    repository = IntelligenceRepository(db_path)
    repository.ensure_model_registered(
        get_model_manifest(DETECTOR_MODEL_ID),
        local_path="verified-test-model.onnx",
    )
    repository.ensure_model_registered(
        get_model_manifest(IDENTITY_MODEL_ID),
        local_path="verified-test-model.onnx",
    )
    with sqlite3.connect(db_path) as conn:
        image_ids = [int(row[0]) for row in conn.execute("SELECT id FROM images ORDER BY id")]

    angle_25 = np.deg2rad(25)
    angle_50 = np.deg2rad(50)
    repository.replace_face_detections(
        project.id,
        {
            image_ids[0]: [
                {
                    "b": [0.1, 0.1, 0.5, 0.5],
                    "px": 30,
                    "embedding": [1.0, 0.0],
                    "identity_model_id": IDENTITY_MODEL_ID,
                    "embedding_preprocessing_version": "test-aligncrop-v1",
                }
            ],
            image_ids[1]: [
                {
                    "b": [0.1, 0.1, 0.5, 0.5],
                    "px": 30,
                    "embedding": [float(np.cos(angle_25)), float(np.sin(angle_25))],
                    "identity_model_id": IDENTITY_MODEL_ID,
                    "embedding_preprocessing_version": "test-aligncrop-v1",
                }
            ],
            image_ids[2]: [
                {
                    "b": [0.1, 0.1, 0.5, 0.5],
                    "px": 30,
                    "embedding": [float(np.cos(angle_50)), float(np.sin(angle_50))],
                    "identity_model_id": IDENTITY_MODEL_ID,
                    "embedding_preprocessing_version": "test-aligncrop-v1",
                }
            ],
        },
        detector_model_id=DETECTOR_MODEL_ID,
    )
    service = FaceIdentityService(db_path)
    assert service.assign_project_faces(project.id) == 1
    pairs = service.face_identity_review_pairs(project.id)
    assert pairs == []
    assert service.prepare_face_identity_review(project.id)["total"] == 3
    pairs = service.face_identity_review_pairs(project.id)
    labels_by_images = {
        frozenset((image_ids[0], image_ids[1])): "same",
        frozenset((image_ids[1], image_ids[2])): "same",
        frozenset((image_ids[0], image_ids[2])): "different",
    }
    for pair in pairs:
        pair_images = frozenset((pair["left_image_id"], pair["right_image_id"]))
        service.label_face_identity_review_pair(
            project.id,
            pair["id"],
            labels_by_images[pair_images],
        )

    before = service.face_identity_calibration_report(project.id)
    assert before["current_groups"]["false_merges"] == 1
    assert service.assign_project_faces(project.id) == 1
    after = service.face_identity_calibration_report(project.id)
    assert after["current_groups"] == before["current_groups"]
    assert after["pairwise_thresholds"]["zero_false_merge_in_sample"]["false_merges"] == 0
    with sqlite3.connect(db_path) as conn:
        faces_before = conn.execute("SELECT COUNT(*) FROM faces").fetchone()[0]
        decisions_before = conn.execute("SELECT COUNT(*) FROM current_decisions").fetchone()[0]
        feedback_before = conn.execute("SELECT COUNT(*) FROM user_feedback").fetchone()[0]

    preview = service.preview_face_identity_calibration(
        project.id,
        similarity_threshold=before["pairwise_thresholds"]["zero_false_merge_in_sample"][
            "threshold"
        ],
    )
    assert preview["group_count"] == 2
    assert preview["writes_performed"] is False
    assert service.face_identity_calibration_report(project.id)["current_groups"] == before[
        "current_groups"
    ]
    balanced_preview = service.preview_face_identity_calibration(
        project.id,
        similarity_threshold=0.5,
    )
    assert balanced_preview["group_count"] == 1
    assert balanced_preview["pairwise_metrics"]["true_same"] == 2
    assert balanced_preview["pairwise_metrics"]["false_merges"] == 1
    assert service.face_identity_calibration_report(project.id)["current_groups"] == before[
        "current_groups"
    ]

    applied = service.apply_face_identity_calibration(
        project.id,
        similarity_threshold=before["pairwise_thresholds"]["zero_false_merge_in_sample"][
            "threshold"
        ],
    )

    assert applied["group_count"] == 2
    assert applied["similarity_threshold"] == pytest.approx(
        before["pairwise_thresholds"]["zero_false_merge_in_sample"]["threshold"]
    )
    assert applied["same_pairs_missed"] == 0
    assert service.face_identity_calibration_report(project.id)["current_groups"]["false_merges"] == 0
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM faces").fetchone()[0] == faces_before
        assert conn.execute("SELECT COUNT(*) FROM current_decisions").fetchone()[0] == decisions_before
        assert conn.execute("SELECT COUNT(*) FROM user_feedback").fetchone()[0] == feedback_before
    assert service.review.get_project_settings(project.id)["face_identity_grouping"]["method"] == "complete_link"

    service.set_settings(
        project.id,
        face_detection_enabled=True,
        face_quality_enabled=False,
        face_identity_enabled=False,
    )
    assert service.intelligence.face_identity_review_summary(project.id) == {
        "total": 0,
        "labeled": 0,
        "remaining": 0,
    }
    assert "face_identity_grouping" not in service.review.get_project_settings(project.id)
    shutdown_writer(db_path)


def test_face_group_merge_review_separates_merges_and_restores_without_decision_changes(
    tmp_path: Path,
) -> None:
    root = tmp_path / "library"
    root.mkdir()
    for index in range(6):
        Image.new("RGB", (48, 48), (100 + index, 120, 140)).save(
            root / f"photo-{index}.jpg"
        )
    project = create_project_manifest(
        root,
        settings={
            "face_detection_enabled": True,
            "face_quality_enabled": False,
            "face_identity_enabled": True,
            "face_identity_grouping": None,
        },
    )
    db_path = project.cache_path / "picpick.db"
    LibraryScanner(db_path).scan(root, project.id)
    repository = IntelligenceRepository(db_path)
    repository.ensure_model_registered(
        get_model_manifest(DETECTOR_MODEL_ID),
        local_path="verified-test-model.onnx",
    )
    repository.ensure_model_registered(
        get_model_manifest(IDENTITY_MODEL_ID),
        local_path="verified-test-model.onnx",
    )
    with sqlite3.connect(db_path) as conn:
        image_ids = [
            int(row[0])
            for row in conn.execute("SELECT id FROM images ORDER BY id")
        ]
    vectors_by_image = [
        [1.0, 0.0],
        [0.0, 1.0],
        [0.1, 0.99],
        [-1.0, 0.0],
        [-0.99, 0.1],
        [0.0, -1.0],
    ]
    detections = {
        image_id: [
            {
                "b": [0.1, 0.1, 0.5, 0.5],
                "px": 30,
                "embedding": vectors_by_image[index],
                "identity_model_id": IDENTITY_MODEL_ID,
                "embedding_preprocessing_version": "test-aligncrop-v1",
            }
        ]
        for index, image_id in enumerate(image_ids)
    }
    detections[image_ids[0]].append(
        {
            "b": [0.5, 0.1, 0.9, 0.5],
            "px": 30,
            "embedding": [0.99, 0.1],
            "identity_model_id": IDENTITY_MODEL_ID,
            "embedding_preprocessing_version": "test-aligncrop-v1",
        }
    )
    repository.replace_face_detections(
        project.id,
        detections,
        detector_model_id=DETECTOR_MODEL_ID,
    )
    with sqlite3.connect(db_path) as conn:
        face_ids = [
            int(row[0])
            for row in conn.execute("SELECT id FROM faces ORDER BY id")
        ]
        conn.execute(
            """INSERT INTO current_decisions(image_id, decision, source, updated_at)
               VALUES (?, 'pick', 'user', '2026-12-03T00:00:00Z')""",
            (image_ids[0],),
        )
        conn.execute(
            """INSERT INTO user_feedback(image_id, feedback_type, value_json, source, created_at)
               VALUES (?, 'pick', '1', 'user', '2026-12-03T00:00:00Z')""",
            (image_ids[0],),
        )
        conn.commit()
    repository.replace_face_people(
        project.id,
        [[(face_id, None)] for face_id in face_ids],
    )
    with sqlite3.connect(db_path) as conn:
        same_photo_group_ids = {
            int(row[0])
            for row in conn.execute(
                """SELECT fp.person_id FROM face_people fp
                   JOIN faces f ON f.id=fp.face_id
                   WHERE f.image_id=? AND fp.assignment_source='model'""",
                (image_ids[0],),
            )
        }
    app = create_app(
        db_path,
        project_id=project.id,
        cache_path=project.cache_path,
        start_job_worker=False,
    )

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        proposals_response = client.get(
            f"/api/v2/projects/{project.id}/face-identity-review/group-merges"
        )
        assert proposals_response.status_code == 200
        initial = proposals_response.json()
        assert initial["group_count"] == 7
        assert len(initial["proposals"]) == 2
        assert not any(
            {
                item["left_group_id"],
                item["right_group_id"],
            }
            == same_photo_group_ids
            for item in initial["proposals"]
        )
        assert "embedding" not in initial["proposals"][0]

        bulk_preview = client.post(
            f"/api/v2/projects/{project.id}/face-identity-review/group-merges/bulk-preview",
            json={"mode": "group_centroids"},
        )
        assert bulk_preview.status_code == 200
        assert bulk_preview.json() == {
            "mode": "group_centroids",
            "group_count_before": 7,
            "group_count_after": 5,
            "merge_count": 2,
            "face_count": 7,
            "similarity_threshold": pytest.approx(0.363),
            "writes_performed": False,
        }
        bulk_applied = client.post(
            f"/api/v2/projects/{project.id}/face-identity-review/group-merges/bulk-apply",
            json={
                "mode": bulk_preview.json()["mode"],
                "group_count_before": bulk_preview.json()["group_count_before"],
                "group_count_after": bulk_preview.json()["group_count_after"],
                "similarity_threshold": bulk_preview.json()["similarity_threshold"],
            },
        )
        assert bulk_applied.status_code == 200, bulk_applied.text
        assert bulk_applied.json()["group_count"] == 5
        assert bulk_applied.json()["mode"] == "group_centroids"
        assert client.get(
            f"/api/v2/projects/{project.id}/face-identity-review/group-merges/status"
        ).json() == {"restore_available": True, "approved_merge_groups": 2}
        restored_bulk = client.post(
            f"/api/v2/projects/{project.id}/face-identity-review/group-merges/restore"
        )
        assert restored_bulk.status_code == 200
        assert restored_bulk.json()["group_count"] == 7
        assert client.get(
            f"/api/v2/projects/{project.id}/face-identity-review/group-merges/status"
        ).json() == {"restore_available": False, "approved_merge_groups": 0}

        initial = client.get(
            f"/api/v2/projects/{project.id}/face-identity-review/group-merges"
        ).json()
        rejected = initial["proposals"][0]
        separated = client.post(
            f"/api/v2/projects/{project.id}/face-identity-review/group-merges",
            json={
                "left_group_id": rejected["left_group_id"],
                "right_group_id": rejected["right_group_id"],
                "decision": "separate",
            },
        )
        assert separated.status_code == 200
        remaining = client.get(
            f"/api/v2/projects/{project.id}/face-identity-review/group-merges"
        ).json()
        assert all(
            (item["left_group_id"], item["right_group_id"])
            != (rejected["left_group_id"], rejected["right_group_id"])
            for item in remaining["proposals"]
        )

        approved = remaining["proposals"][0]
        merged = client.post(
            f"/api/v2/projects/{project.id}/face-identity-review/group-merges",
            json={
                "left_group_id": approved["left_group_id"],
                "right_group_id": approved["right_group_id"],
                "decision": "merge",
            },
        )
        assert merged.status_code == 200, merged.text
        assert merged.json()["group_count"] == 6
        assert merged.json()["restore_available"] is True

        restored = client.post(
            f"/api/v2/projects/{project.id}/face-identity-review/group-merges/restore"
        )
        assert restored.status_code == 200
        assert restored.json()["group_count"] == 7
        with sqlite3.connect(db_path) as conn:
            assert conn.execute(
                "SELECT COUNT(*) FROM current_decisions"
            ).fetchone()[0] == 1
            assert conn.execute(
                "SELECT COUNT(*) FROM user_feedback"
            ).fetchone()[0] == 1
            assert conn.execute(
                "SELECT COUNT(*) FROM face_identity_group_merge_backups"
            ).fetchone()[0] == 0
            assert conn.execute(
                "SELECT COUNT(*) FROM face_identity_group_merge_overrides"
            ).fetchone()[0] == 0
            assert conn.execute(
                "SELECT COUNT(*) FROM face_identity_group_merge_reviews"
            ).fetchone()[0] == 0

        proposal = client.get(
            f"/api/v2/projects/{project.id}/face-identity-review/group-merges"
        ).json()["proposals"][0]
        assert client.post(
            f"/api/v2/projects/{project.id}/face-identity-review/group-merges",
            json={
                "left_group_id": proposal["left_group_id"],
                "right_group_id": proposal["right_group_id"],
                "decision": "merge",
            },
        ).status_code == 200
        repository.replace_face_detections(
            project.id,
            detections,
            detector_model_id=DETECTOR_MODEL_ID,
        )
        with sqlite3.connect(db_path) as conn:
            assert conn.execute(
                "SELECT COUNT(*) FROM face_identity_group_merge_backups"
            ).fetchone()[0] == 0
            assert conn.execute(
                "SELECT COUNT(*) FROM face_identity_group_merge_overrides"
            ).fetchone()[0] == 0
            assert conn.execute(
                "SELECT COUNT(*) FROM face_identity_group_merge_reviews"
            ).fetchone()[0] == 0
            assert conn.execute(
                "SELECT COUNT(*) FROM current_decisions"
            ).fetchone()[0] == 1
            assert conn.execute(
                "SELECT COUNT(*) FROM user_feedback"
            ).fetchone()[0] == 1
    shutdown_writer(db_path)
