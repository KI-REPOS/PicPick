from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from picpick.ai.embeddings.openclip import OpenCLIPEmbeddingModel
from picpick.ai.model_paths import model_file_names, resolve_model_file
from picpick.ai.registry import get_model_manifest


class AestheticQualityAnalyzer:
    """Quality scoring wrapper with a real model path when available.

    The implementation loads the manifest-backed aesthetic head only when its
    shared or legacy project-local checkpoint exists. It never substitutes a
    heuristic numeric score for an unavailable learned quality model.
    """

    def __init__(
        self,
        *,
        model_name: str = "aesthetic_head",
        model_id: str = "aesthetic_head",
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
        self._torch_runtime = None
        self._head = None
        self._clip_model: OpenCLIPEmbeddingModel | None = None

    def _checkpoint_path(self) -> Path:
        checkpoint = resolve_model_file(
            self.model_id,
            self.checkpoint_file_name,
            explicit_path=self.model_path,
            project_cache_path=self.project_cache_path,
        )
        if checkpoint is not None:
            return checkpoint
        raise FileNotFoundError("Aesthetic checkpoint is not installed")

    def _load_head(self):
        if self._torch_runtime is not None and self._head is not None:
            return self._torch_runtime, self._head
        try:
            import torch
            import torch.nn as nn
        except Exception as exc:
            raise RuntimeError("torch is not available") from exc

        checkpoint = self._checkpoint_path()
        self._verify_checkpoint(checkpoint)
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        state_dict = {
            str(key).replace("layers.", "", 1): value
            for key, value in state.items()
        }
        head = nn.Sequential(
            nn.Linear(768, 1024),
            nn.Dropout(0.2),
            nn.Linear(1024, 128),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.Dropout(0.1),
            nn.Linear(64, 16),
            nn.Linear(16, 1),
        )
        head.load_state_dict(state_dict)
        head.eval()
        self._torch_runtime = torch
        self._head = head
        return self._torch_runtime, self._head

    def _verify_checkpoint(self, checkpoint: Path) -> None:
        expected_digest = get_model_manifest(self.model_id).get("checksum_sha256")
        if not isinstance(expected_digest, str) or not expected_digest:
            raise RuntimeError(f"Model '{self.model_id}' has no verified SHA-256 in its registry manifest")
        digest = hashlib.sha256()
        with checkpoint.open("rb") as model_file:
            for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest().lower() != expected_digest.lower():
            raise ValueError(f"Checksum mismatch for model '{self.model_id}'")

    def _heuristic_score(self, image: Image.Image) -> float:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        array = np.asarray(rgb, dtype=np.float32) / 255.0
        if array.size == 0:
            return 0.5
        gray = array.mean(axis=2)
        brightness = float(gray.mean())
        contrast = float(np.std(gray))
        saturation = float(np.std(np.abs(array[..., 0] - gray) + np.abs(array[..., 1] - gray) + np.abs(array[..., 2] - gray)))
        sharpness = float(np.std(np.abs(np.diff(gray, axis=0)) + np.abs(np.diff(gray, axis=1))))
        score = 0.35 + 0.25 * min(1.0, brightness) + 0.25 * min(1.0, contrast) + 0.15 * min(1.0, sharpness * 7.0)
        return float(min(1.0, max(0.0, score)))

    def analyze(self, payload: Any) -> dict[str, Any]:
        if payload is None:
            return {"score": None, "flags": [], "evidence": {}, "model": self.model_name}

        try:
            if isinstance(payload, (str, Path)):
                with Image.open(payload) as image:
                    return self._analyze_image(image)
            return self._analyze_image(payload)
        except (FileNotFoundError, RuntimeError, ValueError, OSError):
            return {"score": None, "flags": ["aesthetic_model_unavailable"], "evidence": {}, "model": self.model_name}

    def _analyze_image(self, image: Any) -> dict[str, Any]:
        try:
            torch, head = self._load_head()
            if self._clip_model is None:
                self._clip_model = OpenCLIPEmbeddingModel(project_cache_path=self.project_cache_path)
            image_vector = np.asarray(self._clip_model.embed(image), dtype=np.float32)
            vector_tensor = torch.from_numpy(image_vector.reshape(1, -1)).float()
            with torch.no_grad():
                raw = float(head(vector_tensor).squeeze(-1).cpu().numpy()[0])
            score = float(1.0 / (1.0 + np.exp(-raw)))
            evidence = {
                "raw_aesthetic": raw,
                "checkpoint": str(self._checkpoint_path()),
                "head": "768:1024:128:64:16:1",
            }
            model = "sac_logos_ava1_l14_linearMSE"
            return {
                "score": float(score),
                "flags": [],
                "evidence": evidence,
                "model": model,
            }
        except (FileNotFoundError, RuntimeError, ValueError, OSError):
            return {"score": None, "flags": ["aesthetic_model_unavailable"], "evidence": {}, "model": self.model_name}


__all__ = ["AestheticQualityAnalyzer"]
