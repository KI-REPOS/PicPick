from __future__ import annotations

from typing import Any


class FakeQualityAnalyzer:
    def __init__(self, *, model_name: str = "quality-fake") -> None:
        self.model_name = model_name

    def analyze(self, payload: Any) -> dict[str, Any]:
        return {"score": 0.7, "flags": [], "evidence": {}, "model": self.model_name}


__all__ = ["FakeQualityAnalyzer"]
