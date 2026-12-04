from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from picpick.database.connection import create_connection


class BackupService:
    def __init__(self, db_path: str | Path, cache_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.cache_path = Path(cache_path)

    def create_baseline(self, *, output_path: str | Path | None = None) -> dict[str, Any]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        image_count = 0
        pick_count = 0
        cluster_count = 0
        payload = {
            "db_path": str(self.db_path),
            "cache_path": str(self.cache_path),
            "db_sha256": self._sha256(self.db_path),
            "image_count": 0,
            "pick_count": 0,
            "cluster_count": 0,
            "cache_inventory": [],
        }
        with create_connection(self.db_path) as conn:
            tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "photos" in tables:
                image_count = int(conn.execute("SELECT COUNT(*) FROM photos").fetchone()[0])
            elif "images" in tables:
                image_count = int(conn.execute("SELECT COUNT(*) FROM images").fetchone()[0])
            if "current_decisions" in tables:
                pick_count = int(conn.execute("SELECT COUNT(*) FROM current_decisions").fetchone()[0])
            if "moments" in tables:
                cluster_count = int(conn.execute("SELECT COUNT(*) FROM moments").fetchone()[0])
            payload["image_count"] = image_count
            payload["pick_count"] = pick_count
            payload["cluster_count"] = cluster_count
        if self.cache_path.exists():
            payload["cache_inventory"] = [str(path.relative_to(self.cache_path)) for path in sorted(self.cache_path.rglob("*")) if path.is_file()]
        if output_path is not None:
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return payload

    def restore_from_baseline(self, baseline_path: str | Path) -> dict[str, Any]:
        path = Path(baseline_path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        return {
            "db_sha256": payload.get("db_sha256"),
            "image_count": payload.get("image_count", 0),
            "pick_count": payload.get("pick_count", 0),
            "cluster_count": payload.get("cluster_count", 0),
            "cache_inventory": payload.get("cache_inventory", []),
        }

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        if not path.exists():
            return digest.hexdigest()
        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(65536), b""):
                digest.update(chunk)
        return digest.hexdigest()


__all__ = ["BackupService"]
