from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from picpick.ai.model_paths import model_file_names, resolve_model_file
from picpick.ai.registry import get_model_manifest


class NIMATechnicalAnalyzer:
    """Manifest-backed NIMA MobileNet technical-quality inference."""

    model_id = "nima_mobilenet_technical"

    def __init__(
        self,
        *,
        project_cache_path: str | Path | None = None,
        model_path: str | Path | None = None,
    ) -> None:
        self.project_cache_path = (
            Path(project_cache_path).expanduser().resolve()
            if project_cache_path is not None
            else None
        )
        self.model_path = (
            Path(model_path).expanduser().resolve()
            if model_path is not None
            else None
        )
        self._model: Any | None = None
        manifest = get_model_manifest(self.model_id)
        file_names = model_file_names(self.model_id, manifest)
        if len(file_names) != 1:
            raise RuntimeError(f"Model '{self.model_id}' must declare exactly one checkpoint")
        self.checkpoint_file_name = file_names[0]

    def _checkpoint_path(self) -> Path:
        checkpoint = resolve_model_file(
            self.model_id,
            self.checkpoint_file_name,
            explicit_path=self.model_path,
            project_cache_path=self.project_cache_path,
        )
        if checkpoint is not None:
            return checkpoint
        raise FileNotFoundError("NIMA technical checkpoint is not installed")

    def _verify_checkpoint(self, checkpoint: Path) -> None:
        manifest = get_model_manifest(self.model_id)
        expected = manifest.get("checksum_sha256")
        if not isinstance(expected, str) or len(expected) != 64:
            raise RuntimeError(f"Model '{self.model_id}' has no SHA-256 registry value")
        digest = hashlib.sha256()
        with checkpoint.open("rb") as model_file:
            for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest().lower() != expected.lower():
            raise ValueError(f"Checksum mismatch for model '{self.model_id}'")

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from tensorflow.keras.applications import MobileNet
            from tensorflow.keras.layers import Dense, Dropout
            from tensorflow.keras.models import Model
        except Exception as exc:
            raise RuntimeError("TensorFlow/Keras is not available") from exc

        checkpoint = self._checkpoint_path()
        self._verify_checkpoint(checkpoint)
        base = MobileNet(
            input_shape=(224, 224, 3),
            weights=None,
            include_top=False,
            pooling="avg",
        )
        dropped = Dropout(0.75)(base.output)
        output = Dense(units=10, activation="softmax")(dropped)
        model = Model(base.inputs, output)
        model.load_weights(str(checkpoint))
        self._model = model
        return model

    def analyze(self, payload: Any) -> dict[str, Any]:
        try:
            if isinstance(payload, (str, Path)):
                with Image.open(payload) as image:
                    return self._analyze_image(image)
            return self._analyze_image(payload)
        except (FileNotFoundError, RuntimeError, ValueError, OSError) as exc:
            return {
                "score": None,
                "flags": ["nima_technical_model_unavailable"],
                "evidence": {"unavailable_reason": f"{type(exc).__name__}: {exc}"},
                "model": self.model_id,
            }

    def _analyze_image(self, image: Image.Image) -> dict[str, Any]:
        model = self._load_model()
        from tensorflow.keras.applications.mobilenet import preprocess_input

        rgb = ImageOps.exif_transpose(image).convert("RGB")
        rgb.thumbnail((224, 224), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (224, 224), (0, 0, 0))
        canvas.paste(
            rgb,
            ((224 - rgb.width) // 2, (224 - rgb.height) // 2),
        )
        pixels = np.asarray(canvas, dtype=np.float32)
        pixels = np.expand_dims(pixels, axis=0)
        probabilities = np.asarray(
            model(preprocess_input(pixels), training=False).numpy()[0],
            dtype=np.float32,
        )
        rating_bins = np.arange(1, 11, dtype=np.float32)
        mean_rating = float(np.dot(probabilities, rating_bins))
        score = max(0.0, min(1.0, mean_rating / 10.0))
        manifest = get_model_manifest(self.model_id)
        return {
            "score": score,
            "flags": [],
            "evidence": {
                "mean_rating": mean_rating,
                "rating_bin_probabilities": probabilities.tolist(),
                "dataset": "TID2013",
                "checkpoint": str(self._checkpoint_path()),
                "registry_id": self.model_id,
                "checksum_sha256": manifest.get("checksum_sha256"),
                "checksum_verification": "registry_observed",
                "license_id": None,
                "commercial_use_status": "unverified",
                "provisional": True,
            },
            "model": self.model_id,
        }


__all__ = ["NIMATechnicalAnalyzer"]
