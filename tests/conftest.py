from __future__ import annotations

from pathlib import Path
from typing import Callable

from PIL import Image
import pytest


@pytest.fixture
def synthetic_image_factory(tmp_path: Path) -> Callable[..., Path]:
    def _factory(
        name: str = "sample",
        *,
        fmt: str | None = None,
        width: int = 1200,
        height: int = 900,
        color: tuple[int, int, int] = (255, 0, 0),
        exif_datetime: str | None = None,
        orientation: int = 1,
    ) -> Path:
        if fmt is None:
            fmt = "JPEG" if name.lower().endswith((".jpg", ".jpeg")) else "PNG"
        if not name.lower().endswith((".jpg", ".jpeg", ".png")):
            suffix = ".jpg" if fmt.upper() == "JPEG" else ".png"
            name = f"{name}{suffix}"

        path = tmp_path / name
        image = Image.new("RGB", (width, height), color=color)
        exif = Image.Exif()
        if exif_datetime is not None:
            exif[36867] = exif_datetime
        if orientation != 1:
            exif[274] = orientation
        if exif:
            image.save(path, format=fmt.upper(), exif=exif)
        else:
            image.save(path, format=fmt.upper())
        return path

    return _factory
