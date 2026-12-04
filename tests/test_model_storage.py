from __future__ import annotations

import sys
from types import SimpleNamespace
from pathlib import Path

import pytest

from picpick.ai.face import OpenCVFaceDetector
from picpick.ai.model_manager import ModelAssetManager
from picpick.ai.model_paths import default_model_root, resolve_model_file, shared_model_roots
from picpick.ai.quality import AestheticQualityAnalyzer


def _write_model(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"m" * 2048)
    return path


def test_default_model_root_uses_local_app_data_on_windows(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr("picpick.ai.model_paths.sys.platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    monkeypatch.delenv("PICPICK_MODEL_ROOT", raising=False)

    assert default_model_root() == tmp_path / "local" / "PicPick" / "models"


def test_shared_model_root_is_reused_by_projects_without_project_copies(
    monkeypatch,
    tmp_path: Path,
) -> None:
    shared_root = tmp_path / "shared-models"
    monkeypatch.setenv("PICPICK_MODEL_ROOT", str(shared_root))
    expected_model = _write_model(shared_root / "openclip_vit_l_14" / "open_clip_model.safetensors")

    first_status = ModelAssetManager(tmp_path / "project-one").get_status()
    second_status = ModelAssetManager(tmp_path / "project-two").get_status()
    first_openclip = next(item for item in first_status if item["model_id"] == "openclip_vit_l_14")
    second_openclip = next(item for item in second_status if item["model_id"] == "openclip_vit_l_14")

    assert Path(first_openclip["local_path"]) == expected_model
    assert second_openclip["local_path"] == first_openclip["local_path"]
    assert second_openclip["manifest_path"] == first_openclip["manifest_path"]
    assert Path(first_openclip["manifest_path"]).is_relative_to(shared_root)
    assert not Path(first_openclip["manifest_path"]).exists()
    assert first_openclip["status"] == "installed"
    assert first_openclip["checksum_verification"] == "unverified"
    assert first_openclip["commercial_use_status"] == "unverified"
    assert not (tmp_path / "project-one" / "models").exists()
    assert not (tmp_path / "project-two" / "models").exists()


def test_model_file_resolution_prioritizes_override_then_shared_then_project(
    monkeypatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr("picpick.ai.model_paths.sys.platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    shared_root = tmp_path / "shared"
    monkeypatch.setenv("PICPICK_MODEL_ROOT", str(shared_root))
    override = _write_model(tmp_path / "override.safetensors")
    shared_file = _write_model(shared_root / "openclip_vit_l_14" / "open_clip_model.safetensors")
    default_file = _write_model(
        default_model_root() / "openclip_vit_l_14" / "open_clip_model.safetensors"
    )
    project_cache = tmp_path / "project"
    project_file = _write_model(
        project_cache / "models" / "openclip_vit_l_14" / "open_clip_model.safetensors"
    )

    def resolve(explicit_path: Path | None = None) -> Path | None:
        return resolve_model_file(
            "openclip_vit_l_14",
            "open_clip_model.safetensors",
            explicit_path=explicit_path,
            project_cache_path=project_cache,
        )

    assert resolve() == shared_file
    assert resolve(override) == override

    shared_file.unlink()
    assert resolve() == default_file
    default_file.unlink()
    assert resolve() == project_file


def test_aesthetic_and_face_assets_use_shared_storage_without_downloading(
    monkeypatch,
    tmp_path: Path,
) -> None:
    shared_root = tmp_path / "shared"
    monkeypatch.setenv("PICPICK_MODEL_ROOT", str(shared_root))
    aesthetic_file = _write_model(
        shared_root / "aesthetic_head" / "improved-aesthetic-predictor.pth"
    )
    cascade_file = _write_model(
        shared_root / "opencv_haar_face" / "haarcascade_frontalface_alt2.xml"
    )

    analyzer = AestheticQualityAnalyzer(project_cache_path=tmp_path / "project")
    detector = OpenCVFaceDetector(tmp_path / "project" / "models" / "opencv_haar_face")

    assert analyzer._checkpoint_path() == aesthetic_file
    assert detector._download_cascade("haarcascade_frontalface_alt2.xml") == cascade_file


def test_missing_face_cascade_is_not_downloaded_implicitly(
    monkeypatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("PICPICK_MODEL_ROOT", str(tmp_path / "shared"))
    monkeypatch.setitem(
        sys.modules,
        "cv2",
        SimpleNamespace(data=SimpleNamespace(haarcascades=str(tmp_path / "bundled"))),
    )
    detector = OpenCVFaceDetector(tmp_path / "project" / "models")

    with pytest.raises(FileNotFoundError, match="explicit approval"):
        detector._download_cascade("missing-face-cascade.xml")


def test_shared_model_roots_put_override_before_platform_default(monkeypatch, tmp_path: Path) -> None:
    override = tmp_path / "override"
    monkeypatch.setenv("PICPICK_MODEL_ROOT", str(override))

    roots = shared_model_roots()

    assert roots[0] == override.resolve()
    assert default_model_root().resolve() in roots
