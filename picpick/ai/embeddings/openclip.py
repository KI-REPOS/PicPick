from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageOps

from picpick.ai.model_paths import model_file_names, resolve_model_file
from picpick.ai.registry import get_model_manifest

_IMAGE_MEAN = np.asarray([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
_IMAGE_STD = np.asarray([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


class OpenCLIPEmbeddingModel:
    """Thin runtime wrapper around open_clip's image encoder.

    The registry is the source of truth for model identity. Runtime weights must
    already exist in the local cache; this wrapper never downloads model files.
    """

    def __init__(
        self,
        *,
        model_name: str = "ViT-L-14",
        model_id: str = "openclip_vit_l_14",
        project_cache_path: str | Path | None = None,
        model_path: str | Path | None = None,
    ) -> None:
        manifest = get_model_manifest(model_id)
        self.model_name = model_name
        self.model_id = model_id
        self.project_cache_path = Path(project_cache_path).expanduser().resolve() if project_cache_path else None
        self.model_path = Path(model_path).expanduser().resolve() if model_path else None
        file_names = model_file_names(model_id, manifest)
        if not file_names:
            raise RuntimeError(f"No local checkpoint path is configured for model '{model_id}'")
        self.checkpoint_file_name = file_names[0]
        self._model = None
        self._device = None
        self._checkpoint_path: Path | None = None

    def _load_runtime(self):
        if self._model is not None:
            return self._model
        try:
            import torch
            import open_clip
            from huggingface_hub import try_to_load_from_cache
        except Exception as exc:  # pragma: no cover - dependency optional in CI
            raise RuntimeError("open_clip is not available") from exc

        pretrained_config = open_clip.get_pretrained_cfg(self.model_name, "openai")
        repository_id = pretrained_config.get("hf_hub")
        checkpoint_path = resolve_model_file(
            self.model_id,
            self.checkpoint_file_name,
            explicit_path=self.model_path,
            project_cache_path=self.project_cache_path,
        )
        if checkpoint_path is None:
            framework_checkpoint = (
                try_to_load_from_cache(repository_id.rstrip("/"), "open_clip_model.safetensors")
                if repository_id
                else None
            )
            if framework_checkpoint and Path(framework_checkpoint).is_file():
                checkpoint_path = Path(framework_checkpoint)
        if checkpoint_path is None:
            raise RuntimeError("OpenCLIP weights are not cached locally; install them with explicit approval first")
        self._verify_managed_checkpoint(checkpoint_path)
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        model, _, _ = open_clip.create_model_and_transforms(
            self.model_name,
            pretrained=str(checkpoint_path),
            device=self._device,
        )
        self._model = model.to(self._device).eval()
        self._checkpoint_path = checkpoint_path
        return self._model

    def _verify_managed_checkpoint(self, checkpoint_path: Path) -> None:
        manifest_path = checkpoint_path.parent / "manifest.json"
        if not manifest_path.is_file():
            return
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise RuntimeError("OpenCLIP local model manifest could not be read") from exc
        if not isinstance(manifest, dict):
            raise RuntimeError("OpenCLIP local model manifest must be an object")
        checksum = manifest.get("checksum_sha256")
        configured_path = manifest.get("local_path")
        if isinstance(configured_path, str) and configured_path:
            configured_checkpoint = Path(configured_path).expanduser()
            if not configured_checkpoint.is_absolute():
                configured_checkpoint = checkpoint_path.parent / configured_checkpoint
            if configured_checkpoint.resolve() != checkpoint_path.resolve():
                raise ValueError("OpenCLIP local manifest points outside its registered asset path")
        if (
            manifest.get("id") != self.model_id
            or manifest.get("install_state") not in {"verified", "downloaded_verified"}
            or manifest.get("checksum_verification") not in {"registry_expected", "human_confirmed", "verified"}
            or not isinstance(checksum, str)
            or len(checksum) != 64
        ):
            raise RuntimeError("OpenCLIP checkpoint checksum has not been verified; model loading is disabled")
        digest = hashlib.sha256()
        with checkpoint_path.open("rb") as model_file:
            for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
                digest.update(chunk)
        actual_checksum = digest.hexdigest().lower()
        if actual_checksum != checksum.lower():
            raise ValueError("OpenCLIP checkpoint does not match its verified SHA-256")
        registry_checksum = get_model_manifest(self.model_id).get("checksum_sha256")
        if registry_checksum is not None and actual_checksum != str(registry_checksum).lower():
            raise ValueError("OpenCLIP checkpoint does not match the registry SHA-256")

    @property
    def checkpoint_path(self) -> Path | None:
        return self._checkpoint_path

    def ensure_loaded(self) -> None:
        self._load_runtime()

    def embed_many(self, payloads: Sequence[Any]) -> list[list[float]]:
        if not payloads:
            return []
        model = self._load_runtime()
        try:
            import torch
        except Exception as exc:  # pragma: no cover - dependency optional in CI
            raise RuntimeError("torch is not available") from exc

        images: list[Image.Image] = []
        for payload in payloads:
            if isinstance(payload, (str, Path)):
                with Image.open(payload) as source:
                    images.append(ImageOps.exif_transpose(source).convert("RGB"))
            elif hasattr(payload, "convert"):
                images.append(ImageOps.exif_transpose(payload).convert("RGB"))
            else:
                raise TypeError(f"Unsupported payload type for embedding: {type(payload)!r}")

        try:
            import cv2
            from concurrent.futures import ThreadPoolExecutor
        except ImportError as exc:
            raise RuntimeError("OpenCLIP embedding preprocessing requires opencv-python") from exc

        def load_image(image: Image.Image) -> np.ndarray:
            rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"), dtype=np.uint8)
            resized = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
            pixels = resized.astype(np.float32) / 255.0
            normalized = (pixels - _IMAGE_MEAN) / _IMAGE_STD
            return normalized.transpose(2, 0, 1)

        worker_count = min(6, len(images))
        with ThreadPoolExecutor(max_workers=worker_count) as pool:
            tensors = list(pool.map(load_image, images))
        tensor = torch.stack([torch.from_numpy(item) for item in tensors]).to(self._device)
        with torch.no_grad():
            vectors = np.asarray(model.encode_image(tensor).float().cpu().numpy(), dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        normalized = vectors / np.maximum(norms, 1e-12)
        return [[float(value) for value in vector] for vector in normalized]

    def embed_text(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load_runtime()
        try:
            import open_clip
            import torch
        except Exception as exc:  # pragma: no cover - dependency optional in CI
            raise RuntimeError("open_clip is not available") from exc

        tokenizer = open_clip.get_tokenizer(self.model_name)
        tokens = tokenizer(list(texts)).to(self._device)
        with torch.no_grad():
            vectors = np.asarray(model.encode_text(tokens).float().cpu().numpy(), dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        normalized = vectors / np.maximum(norms, 1e-12)
        return [[float(value) for value in vector] for vector in normalized]

    def embed(self, payload: Any) -> list[float]:
        return self.embed_many([payload])[0]


__all__ = ["OpenCLIPEmbeddingModel"]
