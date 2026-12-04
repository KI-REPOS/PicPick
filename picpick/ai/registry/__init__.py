"""Owns Model manifests, checksums, licenses, and device controls; must not load unverified model files."""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.request import urlopen

from picpick.ai.model_paths import model_file_names, shared_model_roots

_DEFAULT_MANIFESTS: dict[str, dict[str, Any]] = {
    "openclip_vit_l_14": {
        "id": "openclip_vit_l_14",
        "display_name": "OpenCLIP ViT-L/14",
        "version": "2.1",
        "model_kind": "embedding",
        "purpose": "image embedding and similarity",
        "source_uri": "https://huggingface.co/timm/vit_large_patch14_clip_224.openai/resolve/main/open_clip_model.safetensors",
        "local_path": None,
        "runtime": "open_clip",
        "size": "~1.2 GB",
        "checksum_sha256": None,
        "license_id": None,
        "license_url": None,
        "commercial_use_status": "unverified",
        "install_policy": "on_demand",
        "install_state": "not_installed",
        "device_requirements_json": {"min_vram_gb": 4, "supports_cpu": True},
        "input_spec_json": {"kind": "image", "resize": "aspect-preserving"},
        "output_spec_json": {"kind": "float16_vector"},
    },
    "opencv_haar_face": {
        "id": "opencv_haar_face",
        "display_name": "OpenCV Haar face and smile",
        "version": "4.12",
        "model_kind": "face",
        "purpose": "face bounding boxes, smile evidence, and face sharpness",
        "source_uri": None,
        "local_path": None,
        "runtime": "opencv",
        "size": "bundled cascades",
        "checksum_sha256": None,
        "license_id": None,
        "license_url": None,
        "commercial_use_status": "bundled",
        "install_policy": "bundled",
        "install_state": "installed",
        "device_requirements_json": {"min_vram_gb": 0, "supports_cpu": True},
        "input_spec_json": {"kind": "image"},
        "output_spec_json": {"kind": "faces", "identity": False, "emotions": ["smiling", "neutral_or_unknown"]},
    },
    "aesthetic_head": {
        "id": "aesthetic_head",
        "display_name": "Aesthetic head",
        "version": "1.0",
        "model_kind": "quality",
        "purpose": "aesthetic quality estimation",
        "source_uri": "https://github.com/christophschuhmann/improved-aesthetic-predictor/raw/main/sac%2Blogos%2Bava1-l14-linearMSE.pth",
        "local_path": "improved-aesthetic-predictor.pth",
        "runtime": "torch",
        "size": "~300 MB",
        "checksum_sha256": "21dd590f3ccdc646f0d53120778b296013b096a035a2718c9cb0d511bff0f1e0",
        "license_id": None,
        "license_url": None,
        "commercial_use_status": "unverified",
        "install_policy": "optional",
        "install_state": "downloaded_verified",
        "device_requirements_json": {"min_vram_gb": 2, "supports_cpu": True},
        "input_spec_json": {"kind": "image"},
        "output_spec_json": {"kind": "score"},
    },
    "opencv_face_detection_yunet": {
        "id": "opencv_face_detection_yunet",
        "display_name": "OpenCV Zoo YuNet",
        "version": "2023mar",
        "model_kind": "face",
        "purpose": "face detection and five-point alignment landmarks",
        "source_uri": "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "local_path": "face_detection_yunet_2023mar.onnx",
        "file_names": ["face_detection_yunet_2023mar.onnx"],
        "runtime": "opencv_dnn",
        "size": "232,589 bytes",
        "checksum_sha256": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        "license_id": "MIT",
        "license_url": "https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/LICENSE",
        "commercial_use_status": "verified",
        "install_policy": "on_demand",
        "install_state": "not_installed",
        "device_requirements_json": {"min_vram_gb": 0, "supports_cpu": True},
        "input_spec_json": {"kind": "image"},
        "output_spec_json": {"kind": "faces", "landmarks": 5},
    },
    "opencv_face_recognition_sface": {
        "id": "opencv_face_recognition_sface",
        "display_name": "OpenCV Zoo SFace",
        "version": "2021dec",
        "model_kind": "face",
        "purpose": "opt-in face identity embeddings",
        "source_uri": "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "local_path": "face_recognition_sface_2021dec.onnx",
        "file_names": ["face_recognition_sface_2021dec.onnx"],
        "runtime": "opencv_dnn",
        "size": "38,696,353 bytes",
        "checksum_sha256": "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
        "license_id": "Apache-2.0",
        "license_url": "https://github.com/opencv/opencv_zoo/blob/main/models/face_recognition_sface/LICENSE",
        "commercial_use_status": "verified",
        "install_policy": "on_demand",
        "install_state": "not_installed",
        "device_requirements_json": {"min_vram_gb": 0, "supports_cpu": True},
        "input_spec_json": {"kind": "aligned_face"},
        "output_spec_json": {"kind": "float32_face_embedding"},
    },
    "mediapipe_face_landmarker": {
        "id": "mediapipe_face_landmarker",
        "display_name": "MediaPipe Face Landmarker",
        "version": "float16-latest",
        "model_kind": "face",
        "purpose": "facial landmarks, blendshape expression evidence, and coarse pose evidence",
        "source_uri": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
        "local_path": "face_landmarker.task",
        "file_names": ["face_landmarker.task"],
        "runtime": "mediapipe",
        "size": "3,758,596 bytes",
        "checksum_sha256": None,
        "license_id": None,
        "license_url": None,
        "commercial_use_status": "unverified",
        "install_policy": "optional",
        "install_state": "not_installed",
        "device_requirements_json": {"min_vram_gb": 0, "supports_cpu": True},
        "input_spec_json": {"kind": "image"},
        "output_spec_json": {"kind": "landmarks"},
    },
    "nima_mobilenet_technical": {
        "id": "nima_mobilenet_technical",
        "display_name": "NIMA MobileNet Technical",
        "version": "0.11-tid2013",
        "model_kind": "quality",
        "purpose": "technical image quality estimation",
        "source_uri": "https://raw.githubusercontent.com/idealo/image-quality-assessment/master/models/MobileNet/weights_mobilenet_technical_0.11.hdf5",
        "local_path": "weights_mobilenet_technical_0.11.hdf5",
        "file_names": ["weights_mobilenet_technical_0.11.hdf5"],
        "runtime": "tensorflow",
        "size": "13,174,216 bytes",
        "checksum_sha256": "78c8bb95098fd27695de4147465f4fd504d0ca5e11699a487534854b5aeb3036",
        "license_id": None,
        "license_url": None,
        "commercial_use_status": "unverified",
        "install_policy": "optional",
        "install_state": "downloaded_verified",
        "device_requirements_json": {"min_vram_gb": 0, "supports_cpu": True},
        "input_spec_json": {"kind": "image", "size": [224, 224], "format": "rgb"},
        "output_spec_json": {"kind": "technical_score", "classes": 10, "calibration": "provisional"},
    },
    "musiq_spaq": {
        "id": "musiq_spaq",
        "display_name": "MUSIQ SPAQ",
        "version": "spaq",
        "model_kind": "quality",
        "purpose": "multi-scale perceptual image quality estimation",
        "source_uri": "https://storage.googleapis.com/gresearch/musiq/spaq_ckpt.npz",
        "local_path": "spaq_ckpt.npz",
        "file_names": ["spaq_ckpt.npz"],
        "runtime": "tensorflow",
        "size": "162,945,940 bytes",
        "checksum_sha256": "416581bd53dfa656dc4b6d5ee8747b06ddd60021946164152bad9f0e1161d077",
        "license_id": None,
        "license_url": None,
        "commercial_use_status": "unverified",
        "install_policy": "optional",
        "install_state": "downloaded_verified",
        "device_requirements_json": {"min_vram_gb": 0, "supports_cpu": True},
        "input_spec_json": {"kind": "image", "scales": [224, 384, "native"]},
        "output_spec_json": {"kind": "technical_score", "calibration": "provisional"},
    },
}

class _ManifestRegistry(dict):
    def __call__(self) -> dict[str, dict[str, Any]]:
        return {key: dict(value) for key, value in self.items()}


DEFAULT_MODEL_MANIFESTS = _ManifestRegistry({key: dict(value) for key, value in _DEFAULT_MANIFESTS.items()})


def default_model_manifests() -> dict[str, dict[str, Any]]:
    return DEFAULT_MODEL_MANIFESTS()


def get_model_manifest(model_id: str) -> dict[str, Any]:
    manifests = DEFAULT_MODEL_MANIFESTS
    if model_id not in manifests:
        raise KeyError(f"Unknown model manifest: {model_id}")
    return dict(manifests[model_id])


def ensure_installed(
    model_id: str,
    *,
    user_approved: bool = False,
    download_path: str | Path | None = None,
) -> dict[str, Any]:
    manifest = get_model_manifest(model_id)
    if not user_approved:
        raise PermissionError(f"Model '{model_id}' requires explicit user approval before download or install.")
    if download_path is None:
        raise ValueError("download_path must point to an existing model file; use download_model to fetch weights")
    path = Path(download_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Model file does not exist: {path}")
    digest = _sha256_file(path)
    expected_digest = manifest.get("checksum_sha256")
    if expected_digest is not None and digest.lower() != str(expected_digest).lower():
        raise ValueError(f"Checksum mismatch for model '{model_id}'")
    manifest["local_path"] = str(path)
    manifest["checksum_sha256"] = digest
    manifest["install_state"] = "downloaded_verified" if expected_digest is not None else "downloaded_unverified"
    manifest["checksum_verification"] = (
        "registry_expected" if expected_digest is not None else "observed_only"
    )
    return manifest


def download_model(
    model_id: str,
    *,
    user_approved: bool = False,
    model_root: str | Path | None = None,
) -> dict[str, Any]:
    if not user_approved:
        raise PermissionError(f"Model '{model_id}' requires explicit user approval before download.")
    manifest = get_model_manifest(model_id)
    source_uri = manifest.get("source_uri")
    parsed_source = urlparse(source_uri) if isinstance(source_uri, str) else None
    if parsed_source is None or parsed_source.scheme.lower() != "https" or not parsed_source.hostname:
        raise ValueError(f"Model '{model_id}' has no approved HTTPS source")
    file_names = model_file_names(model_id, manifest)
    if len(file_names) != 1:
        raise ValueError(f"Model '{model_id}' must declare exactly one downloadable file")

    root = (
        Path(model_root).expanduser().resolve()
        if model_root is not None
        else shared_model_roots()[0]
    )
    model_dir = root / model_id
    model_dir.mkdir(parents=True, exist_ok=True)
    target = model_dir / file_names[0]
    temporary = target.with_name(f"{target.name}.{uuid.uuid4().hex}.download")
    manifest_temporary: Path | None = None
    expected_digest = manifest.get("checksum_sha256")
    try:
        digest = hashlib.sha256()
        with urlopen(source_uri, timeout=60) as response, temporary.open("wb") as output:
            final_uri = response.geturl()
            if urlparse(final_uri).scheme.lower() != "https":
                raise ValueError(f"Model '{model_id}' download redirected away from HTTPS")
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
                output.write(chunk)
        if temporary.stat().st_size == 0:
            raise ValueError(f"Model '{model_id}' download was empty")
        actual_digest = digest.hexdigest()
        if expected_digest is not None and actual_digest.lower() != str(expected_digest).lower():
            raise ValueError(f"Checksum mismatch for model '{model_id}'")
        os.replace(temporary, target)
        manifest["local_path"] = str(target)
        manifest["checksum_sha256"] = actual_digest
        manifest["install_state"] = (
            "downloaded_verified" if expected_digest is not None else "downloaded_unverified"
        )
        manifest["checksum_verification"] = (
            "registry_expected" if expected_digest is not None else "not_verified"
        )
        manifest_path = model_dir / "manifest.json"
        manifest_temporary = manifest_path.with_name(f"{manifest_path.name}.{uuid.uuid4().hex}.tmp")
        manifest_temporary.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        os.replace(manifest_temporary, manifest_path)
    finally:
        temporary.unlink(missing_ok=True)
        if manifest_temporary is not None:
            manifest_temporary.unlink(missing_ok=True)
    return manifest


def verify_downloaded_model(
    model_id: str,
    *,
    approved_sha256: str,
    model_root: str | Path | None = None,
) -> dict[str, Any]:
    manifest = get_model_manifest(model_id)
    root = Path(model_root).expanduser().resolve() if model_root is not None else shared_model_roots()[0]
    model_dir = root / model_id
    manifest_path = model_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Downloaded model manifest does not exist: {manifest_path}")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if payload.get("id") != model_id:
        raise ValueError(f"Downloaded manifest does not match model '{model_id}'")
    file_names = model_file_names(model_id, manifest)
    if len(file_names) != 1:
        raise ValueError(f"Model '{model_id}' must declare exactly one verifiable file")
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
        raise ValueError(f"Downloaded model path is outside the registered model directory: {model_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Downloaded model file does not exist: {model_path}")
    if len(approved_sha256) != 64 or any(char not in "0123456789abcdefABCDEF" for char in approved_sha256):
        raise ValueError("approved_sha256 must be a 64-character hexadecimal SHA-256")
    actual_digest = _sha256_file(model_path)
    if actual_digest.lower() != approved_sha256.lower():
        raise ValueError(f"Checksum mismatch for model '{model_id}'")
    registry_digest = manifest.get("checksum_sha256")
    if registry_digest is not None and actual_digest.lower() != str(registry_digest).lower():
        raise ValueError(f"Checksum does not match the registry manifest for model '{model_id}'")
    payload["local_path"] = str(model_path)
    payload["checksum_sha256"] = actual_digest
    payload["checksum_verification"] = "human_confirmed"
    payload["install_state"] = "downloaded_verified"
    temporary = manifest_path.with_name(f"{manifest_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        os.replace(temporary, manifest_path)
    finally:
        temporary.unlink(missing_ok=True)
    return {**manifest, **payload}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def remove_model(model_id: str) -> None:
    if model_id not in DEFAULT_MODEL_MANIFESTS:
        raise KeyError(f"Unknown model manifest: {model_id}")
    DEFAULT_MODEL_MANIFESTS[model_id]["install_state"] = "not_installed"
    DEFAULT_MODEL_MANIFESTS[model_id]["local_path"] = None


__all__ = [
    "DEFAULT_MODEL_MANIFESTS",
    "default_model_manifests",
    "download_model",
    "ensure_installed",
    "get_model_manifest",
    "remove_model",
    "verify_downloaded_model",
]
