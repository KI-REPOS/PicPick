from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI

from picpick.api.legacy_compat import router as compatibility_router
from picpick.api.security import LoopbackWriteMiddleware
from picpick.api.v2 import router as v2_router
from picpick.core.export.service import ExportService
from picpick.core.face_identity.service import FaceIdentityService
from picpick.core.feedback.service import FeedbackService
from picpick.core.models.service import ModelAssetService
from picpick.core.projects.compatibility import CompatibilityService
from picpick.core.projects.catalog import ProjectCatalogService
from picpick.core.projects.lifecycle import ProjectLifecycleService
from picpick.core.projects.progress import ProjectProgressService
from picpick.database.writer import get_writer, shutdown_all_writers
from picpick.workers.processor import PersistentStageWorker


def create_app(
    db_path: str | Path,
    *,
    project_id: str,
    cache_path: str | Path,
    output_dir: str | Path | None = None,
    web_index: str | Path | None = None,
    start_job_worker: bool = True,
    landing_ui: bool = False,
    studio_bootstrap: bool = False,
    project_catalog_path: str | Path | None = None,
) -> FastAPI:
    resolved_db = Path(db_path).expanduser().resolve()
    resolved_cache = Path(cache_path).expanduser().resolve()
    resolved_output = Path(output_dir).expanduser().resolve() if output_dir is not None else resolved_cache / "selected"
    resolved_index = Path(web_index).resolve() if web_index is not None else Path(__file__).parents[1] / "web_review" / "index.html"
    resolved_studio = Path(__file__).parents[1] / "web_review" / "studio.html"
    if not resolved_index.is_file():
        raise FileNotFoundError(f"Review UI not found: {resolved_index}")
    if not resolved_studio.is_file():
        raise FileNotFoundError(f"Studio UI not found: {resolved_studio}")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        writer = get_writer(resolved_db)
        app.state.writer = writer
        app.state.managed_writer_paths = {resolved_db}
        app.state.feedback_service = FeedbackService(resolved_db, writer)
        app.state.face_identity_service = FaceIdentityService(resolved_db)
        app.state.model_asset_service = ModelAssetService(resolved_cache)
        worker = PersistentStageWorker(resolved_db, app.state.project_id) if start_job_worker else None
        app.state.job_worker = worker
        if worker is not None:
            worker.start()
        try:
            yield
        finally:
            active_worker = app.state.job_worker
            if active_worker is not None:
                active_worker.stop()
            shutdown_all_writers(list(app.state.managed_writer_paths))

    app = FastAPI(title="PicPick local review", lifespan=lifespan)
    app.state.project_id = project_id
    app.state.db_path = resolved_db
    app.state.cache_path = resolved_cache
    app.state.output_dir = resolved_output
    app.state.web_index = resolved_index
    app.state.studio_index = resolved_studio
    app.state.landing_ui = landing_ui
    app.state.studio_bootstrap = studio_bootstrap
    app.state.managed_writer_paths = {resolved_db}
    app.state.compatibility_service = CompatibilityService(resolved_db, project_id, resolved_cache)
    app.state.export_service = ExportService(resolved_db, project_id, resolved_output)
    app.state.face_identity_service = FaceIdentityService(resolved_db)
    app.state.progress_service = ProjectProgressService(resolved_db)
    app.state.project_lifecycle_service = ProjectLifecycleService()
    app.state.project_catalog_service = ProjectCatalogService(project_catalog_path)
    app.state.start_job_worker = start_job_worker
    app.state.job_worker = None
    app.add_middleware(LoopbackWriteMiddleware)
    app.include_router(compatibility_router)
    app.include_router(v2_router)
    return app


__all__ = ["create_app"]