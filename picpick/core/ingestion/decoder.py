from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from PIL import Image, UnidentifiedImageError

_SUPPORTED_FORMATS = {"JPEG", "PNG"}
_MAX_PIXELS = 100_000_000


class DecoderAdapter(Protocol):
    def probe(self, path: str | Path) -> dict[str, Any]:
        ...

    def decode(self, path: str | Path) -> Image.Image:
        ...


@dataclass(slots=True)
class ProbeResult:
    path: str
    width: int
    height: int
    format: str
    mode: str
    orientation: int
    size: int
    mtime_ns: int
    is_supported: bool = True


class PillowDecoderAdapter:
    """Header-only and decode adapter for JPEG/PNG images, with a decompression guard."""

    @staticmethod
    def _validate_extension(path: Path) -> None:
        suffix = path.suffix.lower()
        if suffix not in {".jpg", ".jpeg", ".png"}:
            raise ValueError(f"unsupported_format:{path.name}")

    @classmethod
    def probe(cls, path: str | Path) -> dict[str, Any]:
        target = Path(path)
        cls._validate_extension(target)

        if not target.exists():
            raise FileNotFoundError(target)

        try:
            with Image.open(target) as image:
                width, height = image.size
                if width * height > _MAX_PIXELS:
                    raise ValueError("decompression_bomb")
                orientation = image.getexif().get(274, 1) or 1
                return {
                    "path": str(target.resolve()),
                    "width": width,
                    "height": height,
                    "format": (image.format or target.suffix.upper().lstrip(".")) if image.format else target.suffix.upper().lstrip("."),
                    "mode": image.mode,
                    "orientation": orientation,
                    "size": target.stat().st_size,
                    "mtime_ns": target.stat().st_mtime_ns,
                    "is_supported": True,
                }
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ValueError(f"unsupported_format:{target.name}") from exc

    @classmethod
    def decode(cls, path: str | Path) -> Image.Image:
        target = Path(path)
        cls._validate_extension(target)
        try:
            with Image.open(target) as image:
                image.load()
                return image.copy()
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ValueError(f"unsupported_format:{target.name}") from exc


__all__ = ["DecoderAdapter", "ProbeResult", "PillowDecoderAdapter"]
