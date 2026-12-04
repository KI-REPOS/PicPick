from __future__ import annotations

import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from picpick.core.ingestion.decoder import PillowDecoderAdapter
from picpick.core.metadata.reader import MetadataReader
from picpick.database.repositories.folders import FolderProfileRepository

_SUPPORTED_SUFFIXES = {".jpg", ".jpeg", ".png"}


def _iter_supported_files(root: Path):
    for path in sorted(root.rglob("*")):
        if path.is_dir():
            continue
        if path.name.startswith("."):
            continue
        if path.suffix.lower() not in _SUPPORTED_SUFFIXES:
            continue
        yield path


class FolderProfiler:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.repository = FolderProfileRepository(self.db_path)

    def probe_folder(self, root: str | Path, project_id: str) -> list[dict[str, Any]]:
        root_path = Path(root).expanduser().resolve()
        profiles: list[dict[str, Any]] = []
        for child in sorted(root_path.iterdir()):
            if not child.is_dir() or child.name.startswith("_"):
                continue
            sampled = self._sample_files(child)
            if not sampled:
                continue
            metrics = self._profile_sampled_files(sampled)
            detected_strategy = self._determine_strategy(metrics)
            folder_rel = str(child.relative_to(root_path))
            record = {
                "project_id": project_id,
                "folder_rel": folder_rel,
                "sampled_count": len(sampled),
                "median_long_side": metrics["median_long_side"],
                "formats_json": json.dumps(metrics["formats"]),
                "has_exif_time_ratio": metrics["has_exif_time_ratio"],
                "mtime_spread_seconds": metrics["mtime_spread_seconds"],
                "detected_strategy": detected_strategy,
                "user_override": None,
                "warnings_json": json.dumps(metrics["warnings"]),
                "probed_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            self._upsert(profile=record)
            profiles.append(record)
        return profiles

    def _sample_files(self, folder: Path) -> list[Path]:
        files = [path for path in _iter_supported_files(folder) if path.suffix.lower() in _SUPPORTED_SUFFIXES]
        if not files:
            return []
        files = sorted(files)
        sample: list[Path] = []
        if files:
            sample.append(files[0])
        if len(files) > 1:
            sample.append(files[-1])
        rng = random.Random(42)
        remaining = [path for path in files if path not in sample]
        sample.extend(rng.sample(remaining, k=min(len(remaining), 10)))
        return sorted(set(sample))[:12]

    def _profile_sampled_files(self, sampled: list[Path]) -> dict[str, Any]:
        widths: list[int] = []
        heights: list[int] = []
        has_exif = 0
        exif_timezone_unknown = 0
        mtimes: list[float] = []
        formats: set[str] = set()
        warnings: list[str] = []

        for path in sampled:
            try:
                probe = PillowDecoderAdapter.probe(path)
            except ValueError:
                continue
            widths.append(probe["width"])
            heights.append(probe["height"])
            formats.add((probe["format"] or "UNKNOWN").upper())
            mtimes.append(path.stat().st_mtime)
            metadata = MetadataReader().read(path)
            if metadata.captured_at_source == "exif":
                has_exif += 1
                if not metadata.captured_at_timezone_known:
                    exif_timezone_unknown += 1

        long_sides = [max(width, height) for width, height in zip(widths, heights)]
        median_long_side = sorted(long_sides)[len(long_sides) // 2] if long_sides else None
        ratio = (has_exif / len(sampled)) if sampled else 0.0
        mtime_spread = max(mtimes) - min(mtimes) if mtimes else 0.0
        if ratio < 0.25:
            warnings.append("low_exif_time_ratio")
        if exif_timezone_unknown:
            warnings.append("exif_timezone_unknown")
        if mtime_spread < 30:
            warnings.append("tiny_mtime_spread")
        if median_long_side is not None and median_long_side < 800:
            warnings.append("low_res_folder")

        return {
            "median_long_side": median_long_side,
            "formats": sorted(formats),
            "has_exif_time_ratio": ratio,
            "mtime_spread_seconds": mtime_spread,
            "warnings": warnings,
        }

    def _determine_strategy(self, metrics: dict[str, Any]) -> str:
        median_long_side = metrics["median_long_side"]
        if median_long_side is None:
            return "use_as_is"
        if median_long_side > 2560:
            return "generate_proxy"
        if median_long_side < 800:
            return "use_as_is"
        return "use_as_is"

    def _upsert(self, *, profile: dict[str, Any]) -> None:
        self.repository.upsert(profile)


def strategy_for(
    image: dict[str, Any],
    folder_profile: dict[str, Any],
    *,
    max_original_dimension: int = 2560,
) -> str:
    long_side = max(int(image.get("width", 0) or 0), int(image.get("height", 0) or 0))
    orientation = int(image.get("orientation", 1) or 1)
    if max_original_dimension <= 0:
        raise ValueError("max_original_dimension must be positive")
    if long_side > max_original_dimension:
        return "generate_proxy"
    if orientation != 1:
        return "generate_proxy"
    if folder_profile.get("user_override"):
        return str(folder_profile["user_override"])
    if folder_profile.get("detected_strategy") == "generate_proxy":
        return "generate_proxy"
    return "use_as_is"


def strategy_reason(
    image: dict[str, Any],
    folder_profile: dict[str, Any],
    *,
    max_original_dimension: int = 2560,
) -> str:
    long_side = max(int(image.get("width", 0) or 0), int(image.get("height", 0) or 0))
    orientation = int(image.get("orientation", 1) or 1)
    if max_original_dimension <= 0:
        raise ValueError("max_original_dimension must be positive")
    if long_side > max_original_dimension:
        return f"long_side_exceeds_{max_original_dimension}_px"
    if orientation != 1:
        return "orientation_requires_normalization"
    if folder_profile.get("user_override") == "generate_proxy":
        return "folder_override_generate_proxy"
    if folder_profile.get("user_override") == "use_as_is":
        return "folder_override_use_as_is"
    if folder_profile.get("detected_strategy") == "generate_proxy":
        return "folder_profile_requires_proxy"
    return "within_as_is_limits"


__all__ = ["FolderProfiler", "strategy_for", "strategy_reason"]
