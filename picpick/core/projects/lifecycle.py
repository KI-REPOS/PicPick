from __future__ import annotations

from pathlib import Path

from picpick.database.project_manifest import ProjectManifest, create_project_manifest, open_project_manifest


class ProjectLifecycleService:
    def create_project(self, root: str | Path, name: str) -> ProjectManifest:
        resolved_root = Path(root).expanduser().resolve()
        if not resolved_root.is_dir():
            raise ValueError(f"Photo directory does not exist: {resolved_root}")
        if (resolved_root / "picpick.project.json").exists():
            raise ValueError("This directory already has a PicPick project. Open it instead.")
        if not name.strip():
            raise ValueError("Project name is required")
        return create_project_manifest(resolved_root, name=name.strip())

    def open_or_create(self, root: str | Path) -> ProjectManifest:
        resolved_root = Path(root).expanduser().resolve()
        manifest_path = resolved_root / "picpick.project.json"
        if manifest_path.is_file():
            return open_project_manifest(resolved_root)
        return create_project_manifest(resolved_root)


__all__ = ["ProjectLifecycleService"]