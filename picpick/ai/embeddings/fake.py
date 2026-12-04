from __future__ import annotations

from typing import Any


class FakeEmbeddingModel:
    def __init__(self, *, model_name: str = "fake") -> None:
        self.model_name = model_name

    def embed(self, payload: Any) -> list[float]:
        if payload is None:
            return [0.0, 0.0, 0.0]
        if isinstance(payload, (list, tuple)):
            return [float(value) for value in payload]
        return [float(len(str(payload))), 0.0, 0.0]


__all__ = ["FakeEmbeddingModel"]
