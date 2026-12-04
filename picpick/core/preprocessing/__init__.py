"""Owns orientation-correct proxy and thumbnail generation without touching originals."""

from picpick.core.preprocessing.builder import (
	CLIP_ASPECT_VERSION,
	CLIP_V1_SQUASH_VERSION,
	PREPROCESSING_VERSION,
	DerivativeBuilder,
	preprocess_clip_image,
)
from picpick.core.preprocessing.profiles import (
	DEFAULT_PROXY_PROFILE,
	PROXY_PRESETS,
	ProxyPreset,
	get_proxy_preset,
	list_proxy_presets,
)

__all__ = [
	"CLIP_ASPECT_VERSION",
	"CLIP_V1_SQUASH_VERSION",
	"DEFAULT_PROXY_PROFILE",
	"PREPROCESSING_VERSION",
	"PROXY_PRESETS",
	"ProxyPreset",
	"DerivativeBuilder",
	"get_proxy_preset",
	"list_proxy_presets",
	"preprocess_clip_image",
]
