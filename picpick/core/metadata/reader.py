from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import ExifTags, Image


@dataclass(slots=True)
class ImageMetadata:
    width: int | None = None
    height: int | None = None
    format: str | None = None
    mode: str | None = None
    orientation: int = 1
    captured_at: float | None = None
    captured_at_source: str | None = None
    captured_at_timezone_known: bool = False
    camera_make: str | None = None
    camera_model: str | None = None


class MetadataReader:
    def read(self, path: str | Path) -> ImageMetadata:
        target = Path(path)
        metadata = ImageMetadata()
        try:
            with Image.open(target) as image:
                metadata.width = image.size[0]
                metadata.height = image.size[1]
                metadata.format = image.format
                metadata.mode = image.mode
                exif = image.getexif()
                metadata.orientation = exif.get(274, 1) or 1
                metadata.camera_make = exif.get(271)
                metadata.camera_model = exif.get(272)

                try:
                    exif_ifd = exif.get_ifd(ExifTags.IFD.Exif)
                except (AttributeError, KeyError, TypeError, ValueError):
                    exif_ifd = {}
                captured = exif_ifd.get(36867) or exif.get(36867)
                if captured:
                    try:
                        dt_text = str(captured).strip()[:19]
                        dt = datetime.strptime(dt_text, "%Y:%m:%d %H:%M:%S")
                        subsec = str(exif_ifd.get(37521) or exif.get(37521) or "").strip()
                        if subsec.isdigit():
                            dt = dt.replace(microsecond=int((subsec + "000000")[:6]))
                        offset_text = str(exif_ifd.get(36880) or exif.get(36880) or "").strip()
                        if offset_text:
                            offset_dt = datetime.strptime(offset_text, "%z")
                            offset = offset_dt.utcoffset()
                            if offset is None:
                                raise ValueError("EXIF timezone offset is invalid")
                            dt = dt.replace(tzinfo=timezone(offset))
                            metadata.captured_at_timezone_known = True
                        else:
                            dt = dt.replace(tzinfo=timezone.utc)
                        metadata.captured_at = dt.timestamp()
                        metadata.captured_at_source = "exif"
                    except ValueError:
                        metadata.captured_at_source = "unknown"
                        metadata.captured_at = None
                if metadata.captured_at is None:
                    metadata.captured_at = target.stat().st_mtime
                    metadata.captured_at_source = "mtime"
                    metadata.captured_at_timezone_known = True
        except Exception:
            metadata.captured_at_source = "unknown"
            metadata.captured_at = target.stat().st_mtime if target.exists() else None
            metadata.captured_at_timezone_known = False
        return metadata


__all__ = ["ImageMetadata", "MetadataReader"]
