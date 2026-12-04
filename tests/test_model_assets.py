from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import pytest

from picpick.ai.model_manager import ModelAssetManager
from picpick.api.app import create_app
from picpick.core.models.service import ModelAssetService
from picpick.database.project_manifest import create_project_manifest


def test_model_asset_status_exposes_downloadable_manifest_assets(tmp_path: Path) -> None:
    assets = {
        item["model_id"]: item
        for item in ModelAssetManager(tmp_path / "cache", model_root=tmp_path / "models").get_status()
    }

    assert assets["openclip_vit_l_14"]["downloadable"] is True
    assert assets["aesthetic_head"]["downloadable"] is True
    assert assets["nima_mobilenet_technical"]["downloadable"] is True
    assert assets["musiq_spaq"]["downloadable"] is True
    assert assets["mediapipe_face_landmarker"]["downloadable"] is True
    assert assets["opencv_face_detection_yunet"]["downloadable"] is True
    assert assets["opencv_face_recognition_sface"]["downloadable"] is True
    assert assets["opencv_haar_face"]["downloadable"] is False


def test_model_asset_install_and_human_checksum_verification(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_bytes = b"mediapipe asset fixture" * 100
    expected_hash = hashlib.sha256(model_bytes).hexdigest()

    class FakeResponse:
        def __init__(self) -> None:
            self.remaining = model_bytes

        def __enter__(self) -> FakeResponse:
            return self

        def __exit__(self, *_args: Any) -> None:
            _ = _args

        def read(self, size: int = -1) -> bytes:
            payload, self.remaining = self.remaining[:size], self.remaining[size:]
            return payload

        def geturl(self) -> str:
            return (
                "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                "face_landmarker/float16/latest/face_landmarker.task"
            )

    def fake_urlopen(_source_uri: str, *, timeout: int) -> FakeResponse:
        assert _source_uri.startswith("https://")
        assert timeout == 60
        return FakeResponse()

    monkeypatch.setattr("picpick.ai.registry.urlopen", fake_urlopen)
    model_root = tmp_path / "models"
    service = ModelAssetService(tmp_path / "cache", model_root=model_root)

    try:
        service.install_asset("mediapipe_face_landmarker", approved=False)
    except PermissionError:
        pass
    else:
        raise AssertionError("Model downloads must require explicit approval")
    assert not model_root.exists()

    downloaded = service.install_asset("mediapipe_face_landmarker", approved=True)
    assert downloaded["status"] == "downloaded_unverified"
    assert downloaded["checksum_verification"] == "not_verified"

    verified = service.verify_asset(
        "mediapipe_face_landmarker",
        approved_sha256=expected_hash,
    )
    assert verified["status"] == "downloaded_verified"
    assert verified["checksum_verification"] == "human_confirmed"
    assert ModelAssetManager(tmp_path / "cache", model_root=model_root).get_status()


def test_model_install_and_verify_api_supports_registered_non_face_assets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = create_project_manifest(tmp_path / "library")
    app = create_app(
        project.cache_path / "picpick.db",
        project_id=project.id,
        cache_path=project.cache_path,
        start_job_worker=False,
    )
    model_bytes = b"mediapipe asset fixture" * 100
    expected_hash = hashlib.sha256(model_bytes).hexdigest()

    class FakeResponse:
        def __init__(self) -> None:
            self.remaining = model_bytes

        def __enter__(self) -> FakeResponse:
            return self

        def __exit__(self, *_args: Any) -> None:
            _ = _args

        def read(self, size: int = -1) -> bytes:
            payload, self.remaining = self.remaining[:size], self.remaining[size:]
            return payload

        def geturl(self) -> str:
            return (
                "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                "face_landmarker/float16/latest/face_landmarker.task"
            )

    def fake_urlopen(_source_uri: str, *, timeout: int) -> FakeResponse:
        assert _source_uri.startswith("https://")
        assert timeout == 60
        return FakeResponse()

    monkeypatch.setattr("picpick.ai.registry.urlopen", fake_urlopen)
    app.state.model_asset_service = ModelAssetService(
        project.cache_path,
        model_root=tmp_path / "models",
    )

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        denied = client.post(
            "/api/v2/models/mediapipe_face_landmarker/install",
            json={"approved": False},
        )
        assert denied.status_code == 403

        installed = client.post(
            "/api/v2/models/mediapipe_face_landmarker/install",
            json={"approved": True},
        )
        assert installed.status_code == 200
        assert installed.json()["status"] == "downloaded_unverified"

        verified = client.post(
            "/api/v2/models/mediapipe_face_landmarker/verify",
            json={"approved_sha256": expected_hash},
        )
        assert verified.status_code == 200
        assert verified.json()["checksum_verification"] == "human_confirmed"
