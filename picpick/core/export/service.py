from __future__ import annotations

import csv
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from picpick.database.repositories.compat import get_export_candidates

ExportMode = Literal["manifest", "filename_list", "hardlink", "copy"]


class ExportService:
    def __init__(self, db_path: str | Path, project_id: str, output_dir: str | Path) -> None:
        self.db_path = Path(db_path)
        self.project_id = project_id
        self.output_dir = Path(output_dir).expanduser().resolve()

    def export(
        self,
        mode: ExportMode = "hardlink",
        *,
        filename_format: Literal["txt", "csv"] = "txt",
    ) -> dict[str, Any]:
        if mode not in ("manifest", "filename_list", "hardlink", "copy"):
            raise ValueError(f"Unsupported export mode: {mode}")
        if filename_format not in ("txt", "csv"):
            raise ValueError(f"Unsupported filename list format: {filename_format}")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        candidates = get_export_candidates(self.db_path, self.project_id)
        exported: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []
        collisions: list[dict[str, Any]] = []
        hardlink_fallbacks: list[dict[str, Any]] = []
        hardlinked = 0

        if mode in ("manifest", "filename_list"):
            for candidate in candidates:
                original = Path(candidate["original_path"])
                if not original.is_file():
                    skipped.append({"id": candidate["id"], "original_path": str(original), "reason": "original_missing"})
                    continue
                exported.append(
                    {
                        "id": candidate["id"],
                        "original_path": str(original),
                        "relative_path": str(candidate["relative_path"]),
                        "file_name": candidate["file_name"],
                        "score": candidate["score"],
                        "decision_source": candidate["decision_source"],
                        "reason": candidate["reason"],
                    }
                )
            report = self._write_report(mode, exported, skipped, collisions, hardlink_fallbacks)
            if mode == "filename_list":
                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
                filename_path = self.output_dir / f"picpick-selected-filenames-{stamp}.{filename_format}"
                if filename_format == "txt":
                    filename_path.write_text(
                        "".join(f"{item['file_name']}\n" for item in exported),
                        encoding="utf-8",
                    )
                else:
                    with filename_path.open("w", encoding="utf-8", newline="") as csv_file:
                        writer = csv.DictWriter(
                            csv_file,
                            fieldnames=["file_name", "relative_path", "original_path"],
                        )
                        writer.writeheader()
                        writer.writerows(
                            {
                                "file_name": item["file_name"],
                                "relative_path": item["relative_path"],
                                "original_path": item["original_path"],
                            }
                            for item in exported
                        )
                report["filenames"] = str(filename_path)
                report["filename_format"] = filename_format
            return {
                "exported": len(exported),
                "hardlinked": 0,
                "folder": str(self.output_dir),
                "skipped": skipped,
                "collisions": collisions,
                "report": report,
            }

        for candidate in candidates:
            original = Path(candidate["original_path"])
            if not original.is_file():
                skipped.append({"id": candidate["id"], "original_path": str(original), "reason": "original_missing"})
                continue

            relative = Path(candidate["relative_path"])
            destination = self._destination_for(relative, int(candidate["id"]))
            if destination is None:
                skipped.append({"id": candidate["id"], "original_path": str(original), "reason": "invalid_relative_path"})
                continue

            destination.parent.mkdir(parents=True, exist_ok=True)
            requested_destination = destination
            if destination.exists():
                destination = self._collision_destination(destination, int(candidate["id"]))
                collisions.append(
                    {
                        "id": candidate["id"],
                        "original_path": str(original),
                        "requested_path": str(requested_destination.relative_to(self.output_dir)),
                        "exported_path": str(destination.relative_to(self.output_dir)),
                    }
                )

            try:
                if mode == "hardlink":
                    try:
                        os.link(original, destination)
                        hardlinked += 1
                    except OSError as exc:
                        shutil.copy2(original, destination)
                        hardlink_fallbacks.append(
                            {"id": candidate["id"], "reason": f"{type(exc).__name__}: {exc}"}
                        )
                else:
                    shutil.copy2(original, destination)
            except OSError as exc:
                skipped.append(
                    {
                        "id": candidate["id"],
                        "original_path": str(original),
                        "destination": str(destination),
                        "reason": f"{type(exc).__name__}: {exc}",
                    }
                )
                continue

            exported.append(
                {
                    "id": candidate["id"],
                    "original_path": str(original),
                    "relative_path": str(destination.relative_to(self.output_dir)).replace(os.sep, "/"),
                    "file_name": destination.name,
                    "score": candidate["score"],
                    "decision_source": candidate["decision_source"],
                    "reason": candidate["reason"],
                }
            )

        report = self._write_report(mode, exported, skipped, collisions, hardlink_fallbacks)
        return {
            "exported": len(exported),
            "hardlinked": hardlinked,
            "folder": str(self.output_dir),
            "skipped": skipped,
            "collisions": collisions,
            "report": report,
        }

    def _destination_for(self, relative_path: str | Path, image_id: int) -> Path | None:
        relative = Path(relative_path)
        if relative.is_absolute() or any(part in ("..", "") for part in relative.parts):
            return None
        destination = self.output_dir / relative
        try:
            destination.resolve().relative_to(self.output_dir)
        except ValueError:
            return None
        return destination

    @staticmethod
    def _collision_destination(destination: Path, image_id: int) -> Path:
        suffix = destination.suffix
        stem = destination.stem
        candidate = destination.with_name(f"{stem}_{image_id:04d}{suffix}")
        counter = 2
        while candidate.exists():
            candidate = destination.with_name(f"{stem}_{image_id:04d}_{counter}{suffix}")
            counter += 1
        return candidate

    def _write_report(
        self,
        mode: ExportMode,
        exported: list[dict[str, Any]],
        skipped: list[dict[str, Any]],
        collisions: list[dict[str, Any]],
        hardlink_fallbacks: list[dict[str, Any]],
    ) -> dict[str, str]:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        manifest_path = self.output_dir / f"picpick-export-{stamp}.json"
        csv_path = self.output_dir / f"picpick-export-{stamp}.csv"
        manifest = {
            "project_id": self.project_id,
            "mode": mode,
            "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "files": exported,
            "skipped": skipped,
            "collisions": collisions,
            "hardlink_fallbacks": hardlink_fallbacks,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        fieldnames = ["id", "original_path", "relative_path", "file_name", "score", "decision_source", "reason"]
        with csv_path.open("w", encoding="utf-8", newline="") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(exported)
        return {"csv": str(csv_path), "manifest": str(manifest_path)}


__all__ = ["ExportMode", "ExportService"]