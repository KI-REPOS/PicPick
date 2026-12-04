from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from picpick.ai.model_paths import model_file_names, resolve_model_file, shared_model_roots
from picpick.ai.registry import DEFAULT_MODEL_MANIFESTS


@dataclass(slots=True)
class ModelAssetStatus:
    model_id: str
    display_name: str
    model_kind: str
    status: str
    local_path: str | None
    manifest_path: str
    checksum_sha256: str | None
    checksum_verification: str
    commercial_use_status: str
    license_id: str | None
    license_url: str | None
    size: str


class ModelAssetManager:
    def __init__(self, cache_path: str | Path, *, model_root: str | Path | None = None) -> None:
        self.cache_path = Path(cache_path).expanduser().resolve()
        self.models_path = self.cache_path / "models"
        self.shared_models_path = (
            Path(model_root).expanduser().resolve() if model_root is not None else shared_model_roots()[0]
        )

    def initialize_manifests(self) -> list[ModelAssetStatus]:
        statuses: list[ModelAssetStatus] = []
        for model_id, manifest in DEFAULT_MODEL_MANIFESTS().items():
            model_dir = self.shared_models_path / model_id
            manifest_path = model_dir / "manifest.json"
            legacy_manifest_path = self.models_path / model_id / "manifest.json"
            if manifest_path.exists():
                payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            elif legacy_manifest_path.exists():
                payload = json.loads(legacy_manifest_path.read_text(encoding="utf-8"))
            else:
                payload = {**manifest, "install_state": "available_manifest"}

            payload = {**manifest, **payload}
            file_names = model_file_names(model_id, payload)
            resolved_files = [
                resolve_model_file(
                    model_id,
                    file_name,
                    explicit_path=(
                        payload.get("local_path")
                        if isinstance(payload.get("local_path"), str)
                        and Path(payload["local_path"]).is_absolute()
                        else None
                    ),
                    shared_model_root=self.shared_models_path,
                    project_cache_path=self.cache_path,
                    min_size_bytes=1001,
                )
                for file_name in file_names
            ]
            resolved_paths = [path for path in resolved_files if path is not None]
            files_installed = bool(file_names) and len(resolved_paths) == len(file_names)
            status = str(payload.get("install_state", "available_manifest"))
            local_path: str | None = None
            if files_installed:
                local_path = (
                    str(resolved_paths[0])
                    if len(resolved_paths) == 1
                    else str(resolved_paths[0].parent)
                )
                if status not in {"verified", "downloaded_verified", "downloaded_unverified"}:
                    status = "installed"
            elif file_names and status in {"installed", "verified", "downloaded_verified", "downloaded_unverified"}:
                status = "not_installed"

            statuses.append(
                ModelAssetStatus(
                    model_id=model_id,
                    display_name=str(payload["display_name"]),
                    model_kind=str(payload["model_kind"]),
                    status=status,
                    local_path=local_path,
                    manifest_path=str(manifest_path),
                    checksum_sha256=(
                        str(payload["checksum_sha256"])
                        if payload.get("checksum_sha256")
                        else None
                    ),
                    checksum_verification=str(
                        payload.get(
                            "checksum_verification",
                            "verified" if status in {"verified", "downloaded_verified"} else "unverified",
                        )
                    ),
                    commercial_use_status=str(payload.get("commercial_use_status", "unverified")),
                    license_id=(
                        str(payload["license_id"])
                        if payload.get("license_id")
                        else None
                    ),
                    license_url=(
                        str(payload["license_url"])
                        if payload.get("license_url")
                        else None
                    ),
                    size=str(payload.get("size", "unknown")),
                )
            )
        return statuses

    def get_status(self) -> list[dict[str, Any]]:
        return [
            {
                "model_id": item.model_id,
                "display_name": item.display_name,
                "model_kind": item.model_kind,
                "status": item.status,
                "local_path": item.local_path,
                "manifest_path": item.manifest_path,
                "checksum_sha256": item.checksum_sha256,
                "checksum_verification": item.checksum_verification,
                "commercial_use_status": item.commercial_use_status,
                "license_id": item.license_id,
                "license_url": item.license_url,
                "size": item.size,
                "downloadable": _is_downloadable(item.model_id),
            }
            for item in self.initialize_manifests()
        ]


def _is_downloadable(model_id: str) -> bool:
    manifest = DEFAULT_MODEL_MANIFESTS()[model_id]
    source_uri = manifest.get("source_uri")
    parsed_source = urlparse(source_uri) if isinstance(source_uri, str) else None
    return bool(
        manifest.get("install_policy") != "bundled"
        and parsed_source is not None
        and parsed_source.scheme.lower() == "https"
        and parsed_source.hostname
        and len(model_file_names(model_id, manifest)) == 1
    )


__all__ = ["ModelAssetManager", "ModelAssetStatus"]
