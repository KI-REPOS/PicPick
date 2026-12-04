from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True, slots=True)
class ProxyPreset:
    profile: str
    label: str
    max_dimension: int
    jpeg_quality: int
    strategy_threshold: int
    preprocessing_version: str

    def to_dict(self) -> dict[str, str | int]:
        return asdict(self)


PROXY_PRESETS = {
    "balanced": ProxyPreset(
        profile="balanced",
        label="Balanced",
        max_dimension=2048,
        jpeg_quality=88,
        strategy_threshold=2560,
        preprocessing_version="v1-2048-384",
    ),
    "compact": ProxyPreset(
        profile="compact",
        label="Compact",
        max_dimension=1600,
        jpeg_quality=82,
        strategy_threshold=1600,
        preprocessing_version="v2-compact-1600-q82-384",
    ),
    "detail": ProxyPreset(
        profile="detail",
        label="Detail",
        max_dimension=2560,
        jpeg_quality=94,
        strategy_threshold=2560,
        preprocessing_version="v2-detail-2560-q94-384",
    ),
}

DEFAULT_PROXY_PROFILE = "balanced"
THUMBNAIL_DIMENSION = 384
THUMBNAIL_QUALITY = 80


def get_proxy_preset(profile: str = DEFAULT_PROXY_PROFILE) -> ProxyPreset:
    try:
        return PROXY_PRESETS[profile]
    except KeyError as exc:
        raise ValueError(f"Unsupported proxy profile: {profile}") from exc


def list_proxy_presets() -> list[dict[str, str | int]]:
    return [preset.to_dict() for preset in PROXY_PRESETS.values()]


__all__ = [
    "DEFAULT_PROXY_PROFILE",
    "PROXY_PRESETS",
    "ProxyPreset",
    "THUMBNAIL_DIMENSION",
    "THUMBNAIL_QUALITY",
    "get_proxy_preset",
    "list_proxy_presets",
]
