from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from picpick.core.preprocessing.profiles import (
    DEFAULT_PROXY_PROFILE,
    THUMBNAIL_DIMENSION,
    THUMBNAIL_QUALITY,
    ProxyPreset,
    get_proxy_preset,
)
from picpick.database.repositories.derivatives import DerivativeRepository

PREPROCESSING_VERSION = get_proxy_preset(DEFAULT_PROXY_PROFILE).preprocessing_version
CLIP_V1_SQUASH_VERSION = "clip-v1-squash-224"
CLIP_ASPECT_VERSION = "clip-v2-aspect-224"


def preprocess_clip_image(
    image: Image.Image,
    *,
    preprocessing_version: str = CLIP_ASPECT_VERSION,
    size: int = 224,
) -> Image.Image:
    if size <= 0:
        raise ValueError("size must be positive")
    source = ImageOps.exif_transpose(image).convert("RGB")
    if preprocessing_version == CLIP_V1_SQUASH_VERSION:
        return source.resize((size, size), Image.Resampling.BICUBIC)
    if preprocessing_version != CLIP_ASPECT_VERSION:
        raise ValueError(f"Unsupported CLIP preprocessing version: {preprocessing_version}")

    source.thumbnail((size, size), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (size, size), (127, 127, 127))
    offset = ((size - source.width) // 2, (size - source.height) // 2)
    canvas.paste(source, offset)
    return canvas


def _build_image_for_task(args: tuple[int, str, str, str]) -> dict[str, Any]:
    image_id, canonical_path, db_path, cache_dir = args
    builder = DerivativeBuilder(db_path, cache_dir)
    return builder.build_for_image(image_id, canonical_path)


class DerivativeBuilder:
    def __init__(self, db_path: str | Path, cache_dir: str | Path | None = None) -> None:
        self.db_path = Path(db_path)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else self.db_path.parent / "_picpick"
        self.proxy_dir = self.cache_dir / "derivatives"
        self.thumb_dir = self.cache_dir / "thumbs"
        self.proxy_dir.mkdir(parents=True, exist_ok=True)
        self.thumb_dir.mkdir(parents=True, exist_ok=True)
        self.repository = DerivativeRepository(self.db_path)

    def generate_proxy(
        self,
        image_id: int,
        image_path: str | Path,
        *,
        preset: ProxyPreset | None = None,
    ) -> dict[str, Any]:
        path = Path(image_path)
        preset = preset or self._preset_for_image(image_id)
        source_fingerprint = self._source_fingerprint(path)
        proxy_name = (
            f"{image_id:05d}.jpg"
            if preset.profile == DEFAULT_PROXY_PROFILE
            else f"{image_id:05d}-{preset.profile}.jpg"
        )
        proxy_file = self.proxy_dir / proxy_name
        thumb_file = self.thumb_dir / f"{image_id:05d}.jpg"

        proxy_current = self.repository.is_up_to_date(
            image_id,
            "proxy",
            source_fingerprint,
            preset.preprocessing_version,
            proxy_file,
        )
        thumb_current = self.repository.is_up_to_date(
            image_id,
            "thumb",
            source_fingerprint,
            PREPROCESSING_VERSION,
            thumb_file,
        )
        if proxy_current and thumb_current:
            self.repository.touch(
                image_id, "proxy", source_fingerprint, preset.preprocessing_version
            )
            self.repository.touch(image_id, "thumb", source_fingerprint, PREPROCESSING_VERSION)
            return self._result(
                image_id, False, source_fingerprint, proxy_file, thumb_file, preset
            )

        try:
            with Image.open(path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                proxy = image.copy()
                proxy.thumbnail(
                    (preset.max_dimension, preset.max_dimension),
                    Image.Resampling.BICUBIC,
                )
                proxy.save(proxy_file, format="JPEG", quality=preset.jpeg_quality, subsampling=0)

                thumb = image.copy()
                thumb.thumbnail(
                    (THUMBNAIL_DIMENSION, THUMBNAIL_DIMENSION),
                    Image.Resampling.BILINEAR,
                )
                thumb.save(thumb_file, format="JPEG", quality=THUMBNAIL_QUALITY, subsampling=0)
        except (OSError, ValueError) as exc:
            self._record_failure(image_id, path, exc)
            raise

        self._upsert_derivative(
            image_id,
            "proxy",
            proxy_file,
            is_original=0,
            width=proxy.size[0],
            height=proxy.size[1],
            quality=preset.jpeg_quality,
            source_fingerprint=source_fingerprint,
            preprocessing_version=preset.preprocessing_version,
        )
        self._upsert_derivative(
            image_id,
            "thumb",
            thumb_file,
            is_original=0,
            width=thumb.size[0],
            height=thumb.size[1],
            quality=THUMBNAIL_QUALITY,
            source_fingerprint=source_fingerprint,
            preprocessing_version=PREPROCESSING_VERSION,
        )
        return self._result(image_id, True, source_fingerprint, proxy_file, thumb_file, preset)

    def use_as_is(
        self,
        image_id: int,
        image_path: str | Path,
        *,
        proxy_profile: str = DEFAULT_PROXY_PROFILE,
    ) -> dict[str, Any]:
        path = Path(image_path)
        source_fingerprint = self._source_fingerprint(path)
        thumb_file = self.thumb_dir / f"{image_id:05d}.jpg"

        if self.repository.is_up_to_date(
            image_id, "thumb", source_fingerprint, PREPROCESSING_VERSION, thumb_file
        ):
            self.repository.clear_proxy_derivatives(image_id)
            self.repository.touch(image_id, "thumb", source_fingerprint, PREPROCESSING_VERSION)
            return {
                "image_id": image_id,
                "created": False,
                "skipped": True,
                "source_fingerprint": source_fingerprint,
                "proxy_path": None,
                "thumb_path": str(thumb_file),
                "proxy_profile": proxy_profile,
                "proxy_max_dimension": None,
                "proxy_quality": None,
                "thumbnail_quality": THUMBNAIL_QUALITY,
            }

        try:
            with Image.open(path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                thumb = image.copy()
                thumb.thumbnail(
                    (THUMBNAIL_DIMENSION, THUMBNAIL_DIMENSION),
                    Image.Resampling.BILINEAR,
                )
                thumb.save(thumb_file, format="JPEG", quality=THUMBNAIL_QUALITY, subsampling=0)
        except (OSError, ValueError) as exc:
            self._record_failure(image_id, path, exc)
            raise

        self._upsert_derivative(
            image_id,
            "thumb",
            thumb_file,
            is_original=1,
            width=thumb.size[0],
            height=thumb.size[1],
            quality=THUMBNAIL_QUALITY,
            source_fingerprint=source_fingerprint,
            preprocessing_version=PREPROCESSING_VERSION,
        )
        self.repository.clear_proxy_derivatives(image_id)
        return {
            "image_id": image_id,
            "created": True,
            "skipped": False,
            "source_fingerprint": source_fingerprint,
            "proxy_path": None,
            "thumb_path": str(thumb_file),
            "proxy_profile": proxy_profile,
            "proxy_max_dimension": None,
            "proxy_quality": None,
            "thumbnail_quality": THUMBNAIL_QUALITY,
        }

    def build_for_image(self, image_id: int, image_path: str | Path) -> dict[str, Any]:
        path = Path(image_path)
        row = self.repository.get_image_processing_record(image_id)
        if row is None:
            raise FileNotFoundError(f"Image {image_id} not found")
        settings = self._parse_settings(row["settings_json"])
        preset = get_proxy_preset(str(settings.get("proxy_profile", DEFAULT_PROXY_PROFILE)))
        if (row["proxy_strategy"] or "generate_proxy") == "use_as_is":
            return self.use_as_is(image_id, path, proxy_profile=preset.profile)
        return self.generate_proxy(image_id, path, preset=preset)

    def build_for_project(self, project_id: str, root: str | Path, workers: int | None = None) -> list[dict[str, Any]]:
        root_path = Path(root)
        worker_count = workers or max(1, min(4, (len(root_path.rglob("*")))))
        results: list[dict[str, Any]] = []
        rows = self.repository.list_project_images(project_id)

        if not rows:
            return results

        tasks = [(int(row["id"]), str(row["canonical_path"]), str(self.db_path), str(self.cache_dir)) for row in rows]

        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            for result in executor.map(_build_image_for_task, tasks):
                results.append(result)
        return results

    def _source_fingerprint(self, path: Path) -> str:
        stat = path.stat()
        return f"{stat.st_size}:{stat.st_mtime_ns}"

    @staticmethod
    def _parse_settings(value: str | dict[str, Any]) -> dict[str, Any]:
        import json

        if isinstance(value, dict):
            settings = value
        else:
            settings = json.loads(value)
        if not isinstance(settings, dict):
            raise ValueError("Project settings must be a JSON object")
        return settings

    def _upsert_derivative(
        self,
        image_id: int,
        derivative_type: str,
        file_path: Path,
        *,
        is_original: int,
        width: int,
        height: int,
        quality: int,
        source_fingerprint: str,
        preprocessing_version: str,
    ) -> None:
        try:
            relative_path = file_path.resolve().relative_to(self.cache_dir.resolve()).as_posix()
        except ValueError as exc:
            raise ValueError(f"Derivative path is outside the project cache: {file_path}") from exc
        self.repository.upsert(
            image_id,
            derivative_type,
            relative_path,
            is_original=is_original,
            width=width,
            height=height,
            quality=quality,
            source_fingerprint=source_fingerprint,
            preprocessing_version=preprocessing_version,
        )

    def _record_failure(self, image_id: int, path: Path, exc: Exception) -> None:
        self.repository.record_failure(image_id, path, exc)

    @staticmethod
    def _result(
        image_id: int,
        created: bool,
        source_fingerprint: str,
        proxy_file: Path,
        thumb_file: Path,
        preset: ProxyPreset,
    ) -> dict[str, Any]:
        return {
            "image_id": image_id,
            "created": created,
            "skipped": not created,
            "source_fingerprint": source_fingerprint,
            "proxy_path": str(proxy_file),
            "thumb_path": str(thumb_file),
            "proxy_profile": preset.profile,
            "proxy_max_dimension": preset.max_dimension,
            "proxy_quality": preset.jpeg_quality,
            "thumbnail_quality": THUMBNAIL_QUALITY,
        }

    def _preset_for_image(self, image_id: int) -> ProxyPreset:
        row = self.repository.get_image_processing_record(image_id)
        if row is None:
            raise FileNotFoundError(f"Image {image_id} not found")
        settings = self._parse_settings(row["settings_json"])
        return get_proxy_preset(str(settings.get("proxy_profile", DEFAULT_PROXY_PROFILE)))


__all__ = ["DerivativeBuilder", "PREPROCESSING_VERSION"]
