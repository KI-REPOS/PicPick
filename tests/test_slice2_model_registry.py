from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from picpick.ai.registry import (
    DEFAULT_MODEL_MANIFESTS,
    download_model,
    ensure_installed,
    get_model_manifest,
    verify_downloaded_model,
)
from picpick.ai.model_manager import ModelAssetManager
from picpick.core.backup.service import BackupService
from picpick.database.migrations.legacy_v1_to_v2 import migrate_legacy_db
from picpick.database.project_manifest import create_project_manifest


def test_registry_manifest_and_user_approval(tmp_path: Path) -> None:
    expected = {
        "openclip_vit_l_14",
        "aesthetic_head",
        "opencv_face_detection_yunet",
        "opencv_face_recognition_sface",
        "mediapipe_face_landmarker",
    }
    manifests = DEFAULT_MODEL_MANIFESTS()
    assert expected.issubset(manifests)
    assert manifests["openclip_vit_l_14"]["install_policy"] in {"bundled", "on_demand", "optional"}
    assert get_model_manifest("openclip_vit_l_14")["checksum_sha256"] is None
    assert manifests["mediapipe_face_landmarker"]["source_uri"].startswith("https://storage.googleapis.com/")
    assert manifests["mediapipe_face_landmarker"]["license_id"] is None
    assert manifests["mediapipe_face_landmarker"]["commercial_use_status"] == "unverified"
    assert manifests["opencv_face_detection_yunet"]["license_id"] == "MIT"
    assert manifests["opencv_face_recognition_sface"]["license_id"] == "Apache-2.0"
    assert manifests["opencv_face_recognition_sface"]["checksum_sha256"] is not None

    with pytest.raises(PermissionError):
        ensure_installed("openclip_vit_l_14", user_approved=False)

    with pytest.raises(ValueError, match="download_path"):
        ensure_installed("openclip_vit_l_14", user_approved=True)

    model_path = tmp_path / "weights.bin"
    model_path.write_bytes(b"test model bytes")
    manifest = ensure_installed("openclip_vit_l_14", user_approved=True, download_path=model_path)
    assert manifest["checksum_sha256"] == hashlib.sha256(model_path.read_bytes()).hexdigest()
    assert manifest["install_state"] == "downloaded_unverified"


def test_model_download_requires_approval_before_network_or_filesystem(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = False

    def reject_network(*args: Any, **kwargs: Any) -> None:
        nonlocal called
        called = True
        _ = (args, kwargs)
        raise AssertionError("network must not be used without approval")

    monkeypatch.setattr("picpick.ai.registry.urlopen", reject_network)
    with pytest.raises(PermissionError):
        download_model(
            "mediapipe_face_landmarker",
            user_approved=False,
            model_root=tmp_path / "models",
        )
    assert not called
    assert not (tmp_path / "models").exists()


def test_approved_model_download_records_actual_hash_without_claiming_verified(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_bytes = b"media-pipe test asset" * 100

    class FakeResponse:
        def __enter__(self) -> "FakeResponse":
            return self

        def __exit__(self, *args: Any) -> None:
            _ = args
            return None

        def read(self, size: int = -1) -> bytes:
            nonlocal model_bytes
            payload, model_bytes = model_bytes[:size], model_bytes[size:]
            return payload

        def geturl(self) -> str:
            return "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"

    def fake_urlopen(source_uri: str, *, timeout: int) -> FakeResponse:
        assert source_uri.startswith("https://")
        assert timeout == 60
        return FakeResponse()

    monkeypatch.setattr("picpick.ai.registry.urlopen", fake_urlopen)
    model_root = tmp_path / "models"
    manifest = download_model(
        "mediapipe_face_landmarker",
        user_approved=True,
        model_root=model_root,
    )
    model_path = model_root / "mediapipe_face_landmarker" / "face_landmarker.task"
    saved_manifest = json.loads(
        (model_root / "mediapipe_face_landmarker" / "manifest.json").read_text(encoding="utf-8")
    )
    assert model_path.read_bytes() == b"media-pipe test asset" * 100
    assert manifest["checksum_sha256"] == hashlib.sha256(model_path.read_bytes()).hexdigest()
    assert manifest["install_state"] == saved_manifest["install_state"] == "downloaded_unverified"
    assert saved_manifest["commercial_use_status"] == "unverified"
    verified = verify_downloaded_model(
        "mediapipe_face_landmarker",
        approved_sha256=manifest["checksum_sha256"],
        model_root=model_root,
    )
    assert verified["install_state"] == "downloaded_verified"
    assert verified["checksum_verification"] == "human_confirmed"
    status = ModelAssetManager(tmp_path / "cache", model_root=model_root).get_status()
    media_pipe = next(item for item in status if item["model_id"] == "mediapipe_face_landmarker")
    assert media_pipe["status"] == "downloaded_verified"
    assert media_pipe["checksum_verification"] == "human_confirmed"
    assert media_pipe["commercial_use_status"] == "unverified"


def test_project_manifest_defaults_face_switches_false(tmp_path: Path) -> None:
    project = create_project_manifest(tmp_path / "picpick-project")
    assert project.settings.get("face_detection_enabled") is False
    assert project.settings.get("face_quality_enabled") is False
    assert project.settings.get("face_identity_enabled") is False


def test_backup_restore_round_trip(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE photos (id INTEGER PRIMARY KEY, path TEXT, user_pick INTEGER, auto_pick INTEGER, cluster_id INTEGER)")
        conn.execute("INSERT INTO photos(path, user_pick, auto_pick, cluster_id) VALUES (?, ?, ?, ?)", ("a.jpg", 1, 1, 1))
        conn.execute("INSERT INTO photos(path, user_pick, auto_pick, cluster_id) VALUES (?, ?, ?, ?)", ("b.jpg", 0, 0, 1))
        conn.commit()

    snapshot_path = tmp_path / "baseline.json"
    backup = BackupService(db_path, tmp_path / "cache")
    baseline = backup.create_baseline(output_path=snapshot_path)
    assert baseline["image_count"] == 2
    assert baseline["db_sha256"]
    restored = backup.restore_from_baseline(snapshot_path)
    assert restored["db_sha256"] == baseline["db_sha256"]


def test_legacy_migration_preserves_user_picks_and_validates_boxes(tmp_path: Path) -> None:
    legacy_path = tmp_path / "wedpick.db"
    with sqlite3.connect(legacy_path) as conn:
        conn.execute("CREATE TABLE photos (id INTEGER PRIMARY KEY, path TEXT, user_pick INTEGER, auto_pick INTEGER, cluster_id INTEGER, ts REAL, faces TEXT, emb BLOB)")
        conn.execute(
            "INSERT INTO photos(path, user_pick, auto_pick, cluster_id, ts, faces, emb) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                "c.jpg",
                1,
                1,
                7,
                123.0,
                json.dumps({"bbox": [0.1, 0.2, 0.5, 0.6]}),
                b"\x00\x00\x00\x00" * 4,
            ),
        )
        conn.execute(
            "INSERT INTO photos(path, user_pick, auto_pick, cluster_id, ts, faces, emb) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                "d.jpg",
                0,
                0,
                7,
                124.0,
                json.dumps({"bbox": [0.1, 0.2, 1.2, 0.6]}),
                b"\x00\x00\x00\x00" * 4,
            ),
        )
        conn.commit()

    target_db = tmp_path / "cache" / "picpick.db"
    report = migrate_legacy_db(legacy_path, target_db, project_id="proj-1", root_path=tmp_path / "library", cache_path=tmp_path / "cache")
    assert report["counts"]["images"] == 2
    assert report["pick_mismatch"] is False
    assert report["validation_errors"] == []

    with sqlite3.connect(target_db) as conn:
        decision_rows = conn.execute("SELECT image_id, decision FROM current_decisions ORDER BY image_id").fetchall()
        rec_rows = conn.execute("SELECT image_id, recommended FROM recommendations ORDER BY image_id").fetchall()
        face_rows = conn.execute("SELECT image_id, bbox_json FROM faces ORDER BY image_id").fetchall()
        assert decision_rows == [(1, "pick"), (2, "reject")]
        assert rec_rows == [(1, 1), (2, 0)]
        assert json.loads(face_rows[0][1])["bbox"][2] <= 1.0
