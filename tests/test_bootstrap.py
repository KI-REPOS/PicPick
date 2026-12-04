from __future__ import annotations

from pathlib import Path

from PIL import Image

import picpick


def test_picpick_version_is_declared() -> None:
    assert picpick.__version__ == "0.0.0"


def test_synthetic_image_factory_creates_images(synthetic_image_factory) -> None:
    path = synthetic_image_factory(
        "photo",
        fmt="JPEG",
        exif_datetime="2024:01:02 03:04:05",
        orientation=6,
    )

    assert isinstance(path, Path)
    assert path.exists()

    with Image.open(path) as image:
        assert image.size == (1200, 900)
        exif = image.getexif()
        assert exif.get(36867) == "2024:01:02 03:04:05"
        assert exif.get(274) == 6
