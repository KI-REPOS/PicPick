from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

_MAX_ANALYSIS_SIDE = 1024
_SHARPNESS_SCALE = 80.0
_CLIP_LOW = 1.0 / 255.0
_CLIP_HIGH = 254.0 / 255.0


class TechnicalQualityDiagnostics:
    """Reports image measurements that are not model-based quality scores."""

    def analyze(self, payload: str | Path | Image.Image) -> dict[str, Any]:
        try:
            if isinstance(payload, (str, Path)):
                with Image.open(payload) as image:
                    return self._analyze_image(image)
            return self._analyze_image(payload)
        except (OSError, ValueError) as exc:
            return {
                "measurements": {
                    "sharpness": None,
                    "exposure": None,
                    "clipping": None,
                    "noise": None,
                    "motion_blur": None,
                },
                "flags": ["technical_image_unreadable"],
                "evidence": {
                    "kind": "deterministic_measurements",
                    "method": "diagnostics-v1",
                    "unavailable_reason": f"{type(exc).__name__}: {exc}",
                },
            }

    def _analyze_image(self, image: Image.Image) -> dict[str, Any]:
        corrected = ImageOps.exif_transpose(image).convert("RGB")
        original_size = corrected.size
        corrected.thumbnail(
            (_MAX_ANALYSIS_SIDE, _MAX_ANALYSIS_SIDE),
            Image.Resampling.LANCZOS,
        )
        rgb = np.asarray(corrected, dtype=np.float32) / 255.0
        if rgb.ndim != 3 or rgb.shape[0] == 0 or rgb.shape[1] == 0:
            raise ValueError("Decoded image has no pixels")

        luminance = (
            0.2126 * rgb[..., 0]
            + 0.7152 * rgb[..., 1]
            + 0.0722 * rgb[..., 2]
        )
        mean_luminance = float(np.mean(luminance))
        exposure = max(0.0, 1.0 - abs(mean_luminance - 0.5) / 0.7)

        clipped_low = np.any(rgb <= _CLIP_LOW, axis=2)
        clipped_high = np.any(rgb >= _CLIP_HIGH, axis=2)
        clipped_fraction = float(np.mean(clipped_low | clipped_high))
        clipped_low_fraction = float(np.mean(clipped_low))
        clipped_high_fraction = float(np.mean(clipped_high))

        sharpness: float | None = None
        laplacian_variance: float | None = None
        if luminance.shape[0] >= 3 and luminance.shape[1] >= 3:
            center = luminance[1:-1, 1:-1]
            laplacian = (
                luminance[:-2, 1:-1]
                + luminance[2:, 1:-1]
                + luminance[1:-1, :-2]
                + luminance[1:-1, 2:]
                - 4.0 * center
            )
            laplacian_variance = float(np.var(laplacian))
            sharpness = 1.0 - math.exp(-_SHARPNESS_SCALE * laplacian_variance)

        flags: list[str] = []
        if clipped_low_fraction >= 0.05:
            flags.append("shadow_clipping")
        if clipped_high_fraction >= 0.05:
            flags.append("highlight_clipping")
        if mean_luminance < 0.2:
            flags.append("low_average_exposure")
        elif mean_luminance > 0.8:
            flags.append("high_average_exposure")
        if sharpness is not None and sharpness < 0.15:
            flags.append("low_edge_detail")

        return {
            "measurements": {
                "sharpness": sharpness,
                "exposure": exposure,
                "clipping": clipped_fraction,
                "noise": None,
                "motion_blur": None,
            },
            "flags": flags,
            "evidence": {
                "kind": "deterministic_measurements",
                "method": "diagnostics-v1",
                "analysis_dimensions": [corrected.width, corrected.height],
                "source_dimensions": list(original_size),
                "mean_luminance": mean_luminance,
                "laplacian_variance": laplacian_variance,
                "clipped_low_fraction": clipped_low_fraction,
                "clipped_high_fraction": clipped_high_fraction,
                "signals": {
                    "sharpness": sharpness,
                    "exposure": exposure,
                    "clipping": clipped_fraction,
                    "noise": None,
                    "motion_blur": None,
                },
                "sharpness_scale": _SHARPNESS_SCALE,
                "clipping_thresholds": [_CLIP_LOW, _CLIP_HIGH],
                "flags": flags,
                "calibration": "uncalibrated",
            },
        }


__all__ = ["TechnicalQualityDiagnostics"]
