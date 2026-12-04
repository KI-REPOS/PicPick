"""Owns the app launcher and lifecycle; must not contain route or SQL business logic."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

from picpick.api.app import create_app
from picpick.core.ingestion.scanner import LibraryScanner
from picpick.core.probing.folder import FolderProfiler
from picpick.database.project_manifest import ProjectManifest, create_project_manifest, open_project_manifest
from picpick.workers.queue import JobQueue
from picpick.workers.stages import (
    AnalyzeStageHandler,
    ClusterStageHandler,
    EmbedStageHandler,
    PreprocessStageHandler,
    ProbeStageHandler,
    ScanStageHandler,
    ScoreStageHandler,
    StageRunner,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="picpick")
    subparsers = parser.add_subparsers(dest="command")

    open_parser = subparsers.add_parser("open", help="open a project root")
    open_parser.add_argument("path")

    scan_parser = subparsers.add_parser("scan", help="scan a library root")
    scan_parser.add_argument("root")
    scan_parser.add_argument("--project-id", default="default-project")
    scan_parser.add_argument("--db", default="picpick.db")

    probe_parser = subparsers.add_parser("probe", help="probe folders for strategy selection")
    probe_parser.add_argument("root")
    probe_parser.add_argument("--project-id", default="default-project")
    probe_parser.add_argument("--db", default="picpick.db")

    run_parser = subparsers.add_parser("run", help="run a named stage")
    run_parser.add_argument("stage")
    run_parser.add_argument("root")
    run_parser.add_argument("--project-id", default="default-project")
    run_parser.add_argument("--db", default="picpick.db")

    stage_parser = subparsers.add_parser("stage", help="execute a stage adapter")
    stage_parser.add_argument("name")
    stage_parser.add_argument("root")
    stage_parser.add_argument("--project-id", default="default-project")
    stage_parser.add_argument("--db", default="picpick.db")

    status_parser = subparsers.add_parser("status", help="show jobs")
    status_parser.add_argument("--db", default="picpick.db")

    serve_parser = subparsers.add_parser("serve", help="start the local web review server")
    serve_parser.add_argument("path", nargs="?", default=None)
    serve_parser.add_argument("--port", type=int, default=8000)
    serve_parser.add_argument("--out", default=None)

    desktop_parser = subparsers.add_parser("desktop", help="launch the optional desktop review shell")
    desktop_parser.add_argument("path", nargs="?", default=".")
    desktop_parser.add_argument("--external-browser", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command in {None, "open"}:
        if args.command == "open":
            manifest = _open_or_create_project(args.path)
            print(f"Project {manifest.id} at {manifest.root} (cache: {manifest.cache_path})")
        else:
            parser.print_help()
        return 0

    if args.command == "scan":
        scanner = LibraryScanner(args.db)
        summary = scanner.scan(args.root, args.project_id)
        print(summary)
        return 0

    if args.command == "probe":
        profiler = FolderProfiler(args.db)
        profiles = profiler.probe_folder(args.root, project_id=args.project_id)
        print(profiles)
        return 0

    if args.command == "run":
        queue = JobQueue(args.db)
        handler_map = {
            "scan": ScanStageHandler(args.db),
            "probe": ProbeStageHandler(args.db),
            "preprocess": PreprocessStageHandler(args.db),
            "embed": EmbedStageHandler(args.db),
            "analyze": AnalyzeStageHandler(args.db),
            "cluster": ClusterStageHandler(args.db),
            "score": ScoreStageHandler(args.db),
        }
        if args.stage not in handler_map:
            raise ValueError(f"Unknown stage: {args.stage}")
        runner = StageRunner(queue, handler_map[args.stage])
        result = runner.run(project_id=args.project_id, job_type=args.stage, root=args.root)
        print(result)
        return 0

    if args.command == "stage":
        queue = JobQueue(args.db)
        handler_map = {
            "scan": ScanStageHandler(args.db),
            "probe": ProbeStageHandler(args.db),
            "preprocess": PreprocessStageHandler(args.db),
            "embed": EmbedStageHandler(args.db),
            "analyze": AnalyzeStageHandler(args.db),
            "cluster": ClusterStageHandler(args.db),
            "score": ScoreStageHandler(args.db),
        }
        if args.name not in handler_map:
            raise ValueError(f"Unknown stage: {args.name}")
        result = handler_map[args.name].run(project_id=args.project_id, root=args.root)
        print(result)
        return 0

    if args.command == "status":
        queue = JobQueue(args.db)
        with __import__("sqlite3").connect(args.db) as conn:
            rows = conn.execute(
                "SELECT id, status, job_type, project_id, progress_current, progress_total FROM jobs ORDER BY created_at DESC"
            ).fetchall()
        print(rows)
        return 0

    if args.command == "serve":
        import uvicorn

        studio_bootstrap = args.path is None
        root = _studio_bootstrap_root() if studio_bootstrap else args.path
        manifest = _open_or_create_project(root)
        app = create_app(
            manifest.cache_path / "picpick.db",
            project_id=manifest.id,
            cache_path=manifest.cache_path,
            output_dir=args.out or manifest.cache_path / "selected",
            landing_ui=True,
            studio_bootstrap=studio_bootstrap,
        )
        if not studio_bootstrap:
            app.state.project_catalog_service.register(manifest)
        print(f"Open http://127.0.0.1:{args.port}")
        uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
        return 0

    if args.command == "desktop":
        from picpick.app.launcher import DesktopLauncher, PyWebViewWindow, SystemBrowser, UvicornLocalService

        browser = SystemBrowser() if args.external_browser else PyWebViewWindow()
        DesktopLauncher(UvicornLocalService(), browser).launch(args.path)
        return 0

    parser.print_help()
    return 0


def _open_or_create_project(path: str | Path) -> ProjectManifest:
    root = Path(path).expanduser().resolve()
    manifest_path = root / "picpick.project.json"
    if manifest_path.is_file():
        return open_project_manifest(root)
    return create_project_manifest(root)


def _studio_bootstrap_root() -> Path:
    if sys.platform == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            return Path(local_app_data).expanduser() / "PicPick" / "Studio"
    return Path.home() / ".local" / "share" / "PicPick" / "Studio"


__all__ = ["main"]
