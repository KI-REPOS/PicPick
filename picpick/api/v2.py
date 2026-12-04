from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from picpick.api.folder_picker import FolderPickerUnavailableError, select_photo_directory
from picpick.core.export.service import ExportService
from picpick.core.face_identity.service import FaceIdentityService
from picpick.core.feedback.service import FeedbackService
from picpick.core.projects.compatibility import CompatibilityService
from picpick.core.projects.progress import ProjectProgressService
from picpick.database.project_manifest import ProjectManifest
from picpick.database.writer import get_writer

router = APIRouter(prefix="/api/v2")
STUDIO_UI_PATH = Path(__file__).parents[1] / "web_review" / "studio.html"


@router.get("/studio")
def studio_ui() -> FileResponse:
    return FileResponse(STUDIO_UI_PATH, media_type="text/html; charset=utf-8")


class OpenProjectRequest(BaseModel):
    path: str


class CreateProjectRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    path: str = Field(min_length=1)


class RenameProjectRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)


class EnqueueJobRequest(BaseModel):
    job_type: Literal["scan", "probe", "preprocess", "embed", "faces", "quality", "cluster", "score", "curate"]
    profile_id: str = "general"
    performance_profile: Literal["fast", "balanced", "best"] = "balanced"
    analysis_options: list[Literal["cluster", "face", "quality"]] = Field(default_factory=list)


class FolderOverrideRequest(BaseModel):
    strategy: Literal["use_as_is", "generate_proxy"]


class ProxyProfileRequest(BaseModel):
    profile: Literal["balanced", "compact", "detail"]


class ExportV2Request(BaseModel):
    mode: Literal["manifest", "filename_list", "hardlink", "copy"] = "manifest"
    filename_format: Literal["txt", "csv"] = "txt"


class MomentReviewLabelRequest(BaseModel):
    moment_id: int
    label: Literal["primary", "alternative"] | None


class ImageDecisionRequest(BaseModel):
    decision: Literal["pick", "reject", "hold", "undecided"]


class FaceSettingsRequest(BaseModel):
    face_detection_enabled: bool
    face_quality_enabled: bool
    face_identity_enabled: bool


class FaceIdentityPairLabelRequest(BaseModel):
    label: Literal["same", "different"]


class FaceIdentityThresholdRequest(BaseModel):
    similarity_threshold: float = Field(ge=-1.0, le=1.0)


class FaceGroupMergeDecisionRequest(BaseModel):
    left_group_id: int = Field(gt=0)
    right_group_id: int = Field(gt=0)
    decision: Literal["merge", "separate"]


class FaceGroupMergeBulkPreviewRequest(BaseModel):
    mode: Literal["group_centroids", "all_face_pairs"] = "group_centroids"


class FaceGroupMergeBulkApplyRequest(FaceGroupMergeBulkPreviewRequest):
    group_count_before: int = Field(ge=0)
    group_count_after: int = Field(ge=0)
    similarity_threshold: float = Field(ge=-1.0, le=1.0)


class ModelInstallRequest(BaseModel):
    approved: bool = False


class ModelVerifyRequest(BaseModel):
    approved_sha256: str = Field(min_length=64, max_length=64)


@router.get("/session")
def active_session(request: Request) -> dict:
    if request.app.state.studio_bootstrap:
        return {"active": False, "project_id": None}
    snapshot = request.app.state.progress_service.snapshot(request.app.state.project_id)
    if snapshot is None:
        raise HTTPException(status_code=404, detail="Project not found")
    return snapshot


@router.post("/folder-picker")
def folder_picker() -> dict[str, str | None]:
    try:
        selected = select_photo_directory()
    except FolderPickerUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"path": str(selected) if selected is not None else None}


@router.post("/projects/open")
def open_project(payload: OpenProjectRequest, request: Request) -> dict:
    try:
        manifest = request.app.state.project_lifecycle_service.open_or_create(payload.path)
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    request.app.state.project_catalog_service.register(manifest)
    return _activate_project(request, manifest)


@router.post("/projects/create")
def create_project(payload: CreateProjectRequest, request: Request) -> dict:
    try:
        manifest = request.app.state.project_lifecycle_service.create_project(
            payload.path,
            payload.name,
        )
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    request.app.state.project_catalog_service.register(manifest)
    return _activate_project(request, manifest)


@router.get("/projects")
def list_projects(request: Request) -> list[dict]:
    return request.app.state.project_catalog_service.list_projects()


@router.put("/projects/{project_id}/name")
def rename_project(
    project_id: str,
    payload: RenameProjectRequest,
    request: Request,
) -> dict:
    try:
        result = request.app.state.project_catalog_service.rename(project_id, payload.name)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Project not found") from exc
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    request.app.state.managed_writer_paths.add(Path(result["cache_path"]) / "picpick.db")
    return result


def _activate_project(request: Request, manifest: ProjectManifest) -> dict:
    db_path = (manifest.cache_path / "picpick.db").resolve()
    current_worker = request.app.state.job_worker
    if current_worker is not None:
        current_worker.stop()
    request.app.state.managed_writer_paths.add(db_path)
    writer = get_writer(db_path)
    request.app.state.project_id = manifest.id
    request.app.state.studio_bootstrap = False
    request.app.state.db_path = db_path
    request.app.state.cache_path = manifest.cache_path
    request.app.state.output_dir = manifest.cache_path / "selected"
    request.app.state.writer = writer
    request.app.state.feedback_service = FeedbackService(db_path, writer)
    request.app.state.face_identity_service = FaceIdentityService(db_path)
    request.app.state.compatibility_service = CompatibilityService(db_path, manifest.id, manifest.cache_path)
    request.app.state.progress_service = ProjectProgressService(db_path)
    request.app.state.export_service = ExportService(db_path, manifest.id, request.app.state.output_dir)
    if request.app.state.start_job_worker:
        from picpick.workers.processor import PersistentStageWorker

        worker = PersistentStageWorker(db_path, manifest.id)
        request.app.state.job_worker = worker
        worker.start()
    snapshot = request.app.state.progress_service.snapshot(manifest.id)
    if snapshot is None:
        raise HTTPException(status_code=500, detail="Project was created but could not be opened")
    return snapshot


@router.get("/projects/{project_id}/status")
def project_status(project_id: str, request: Request) -> dict:
    if project_id != request.app.state.project_id:
        raise HTTPException(status_code=404, detail="Project not found")
    base = request.app.state.compatibility_service.project_status()
    snapshot = request.app.state.progress_service.snapshot(project_id)
    if base is None or snapshot is None:
        raise HTTPException(status_code=404, detail="Project not found")
    return {**base, **{key: value for key, value in snapshot.items() if key not in {"project_id", "name", "status"}}}


@router.get("/projects/{project_id}/clusters")
def project_clusters(project_id: str, request: Request) -> list[list[dict]]:
    if project_id != request.app.state.project_id:
        raise HTTPException(status_code=404, detail="Project not found")
    return request.app.state.compatibility_service.clusters_v2()


@router.put("/projects/{project_id}/face-settings")
def update_face_settings(
    project_id: str,
    payload: FaceSettingsRequest,
    request: Request,
) -> dict:
    if project_id != request.app.state.project_id:
        raise HTTPException(status_code=404, detail="Project not found")
    try:
        settings = request.app.state.face_identity_service.set_settings(
            project_id,
            face_detection_enabled=payload.face_detection_enabled,
            face_quality_enabled=payload.face_quality_enabled,
            face_identity_enabled=payload.face_identity_enabled,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Project not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"settings": settings}


@router.get("/projects/{project_id}/face-groups")
def project_face_groups(project_id: str, request: Request) -> list[dict]:
    if project_id != request.app.state.project_id:
        raise HTTPException(status_code=404, detail="Project not found")
    try:
        return request.app.state.face_identity_service.face_groups(project_id)
    except PermissionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Project not found") from exc


@router.get("/projects/{project_id}/face-groups/{person_id}/images")
def project_face_group_images(
    project_id: str,
    person_id: int,
    request: Request,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=48, ge=1, le=48),
) -> dict:
    if project_id != request.app.state.project_id:
        raise HTTPException(status_code=404, detail="Project not found")
    try:
        images = request.app.state.face_identity_service.face_group_images(
            project_id,
            person_id,
            offset=offset,
            limit=limit,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Project not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if images is None:
        raise HTTPException(status_code=404, detail="Face group not found")
    return images


@router.get("/projects/{project_id}/face-identity-review")
def face_identity_review_summary(project_id: str, request: Request) -> dict:
    if project_id != request.app.state.project_id:
        raise HTTPException(status_code=404, detail="Project not found")
    try:
        return request.app.state.face_identity_service.face_identity_review_summary(project_id)
    except PermissionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Project not found") from exc


@router.get("/projects/{project_id}/face-identity-review/calibration")
def face_identity_calibration_report(project_id: str, request: Request) -> dict:
    if project_id != request.app.state.project_id:
        raise HTTPException(status_code=404, detail="Project not found")
    try:
        return request.app.state.face_identity_service.face_identity_calibration_report(project_id)
    except PermissionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Project not found") from exc


@router.post("/projects/{project_id}/face-identity-review/apply-calibration")
def apply_face_identity_calibration(
    project_id: str,
    request: Request,
    payload: FaceIdentityThresholdRequest,
) -> dict:
    if project_id != request.app.state.project_id:
        raise HTTPException(status_code=404, detail="Project not found")
    try:
        return request.app.state.face_identity_service.apply_face_identity_calibration(
            project_id,
            similarity_threshold=payload.similarity_threshold,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Project not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/projects/{project_id}/face-identity-review/preview-calibration")
def preview_face_identity_calibration(
    project_id: str,
    request: Request,
    payload: FaceIdentityThresholdRequest,
) -> dict:
    if project_id != request.app.state.project_id:
        raise HTTPException(status_code=404, detail="Project not found")
    try:
        return request.app.state.face_identity_service.preview_face_identity_calibration(
            project_id,
            similarity_threshold=payload.similarity_threshold,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Project not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/projects/{project_id}/face-identity-review/group-merges")
def face_group_merge_proposals(project_id: str, request: Request) -> dict:
    if project_id != request.app.state.project_id:
        raise HTTPException(status_code=404, detail="Project not found")
    try:
        return request.app.state.face_identity_service.face_group_merge_proposals(
            project_id
        )
    except PermissionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Project not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/projects/{project_id}/face-identity-review/group-merges/status")
def face_group_merge_status(project_id: str, request: Request) -> dict:
    if project_id != request.app.state.project_id:
        raise HTTPException(status_code=404, detail="Project not found")
    try:
        return request.app.state.face_identity_service.face_group_merge_status(
            project_id
        )
    except PermissionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Project not found") from exc


@router.post("/projects/{project_id}/face-identity-review/group-merges")
def review_face_group_merge_proposal(
    project_id: str,
    payload: FaceGroupMergeDecisionRequest,
    request: Request,
) -> dict:
    if project_id != request.app.state.project_id:
        raise HTTPException(status_code=404, detail="Project not found")
    try:
        return request.app.state.face_identity_service.review_face_group_merge_proposal(
            project_id,
            left_group_id=payload.left_group_id,
            right_group_id=payload.right_group_id,
            decision=payload.decision,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Project not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/projects/{project_id}/face-identity-review/group-merges/bulk-preview")
def preview_bulk_face_group_merges(
    project_id: str,
    payload: FaceGroupMergeBulkPreviewRequest,
    request: Request,
) -> dict:
    if project_id != request.app.state.project_id:
        raise HTTPException(status_code=404, detail="Project not found")
    try:
        return request.app.state.face_identity_service.preview_bulk_face_group_merges(
            project_id,
            mode=payload.mode,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Project not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/projects/{project_id}/face-identity-review/group-merges/bulk-apply")
def apply_bulk_face_group_merges(
    project_id: str,
    payload: FaceGroupMergeBulkApplyRequest,
    request: Request,
) -> dict:
    if project_id != request.app.state.project_id:
        raise HTTPException(status_code=404, detail="Project not found")
    try:
        return request.app.state.face_identity_service.apply_bulk_face_group_merges(
            project_id,
            mode=payload.mode,
            group_count_before=payload.group_count_before,
            group_count_after=payload.group_count_after,
            similarity_threshold=payload.similarity_threshold,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Project not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/projects/{project_id}/face-identity-review/group-merges/restore")
def restore_face_grouping_before_merges(project_id: str, request: Request) -> dict:
    if project_id != request.app.state.project_id:
        raise HTTPException(status_code=404, detail="Project not found")
    try:
        return request.app.state.face_identity_service.restore_face_grouping_before_merges(
            project_id
        )
    except PermissionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Project not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/projects/{project_id}/face-identity-review/pairs")
def prepare_face_identity_review_pairs(project_id: str, request: Request) -> dict:
    if project_id != request.app.state.project_id:
        raise HTTPException(status_code=404, detail="Project not found")
    try:
        summary = request.app.state.face_identity_service.prepare_face_identity_review(project_id)
        pairs = request.app.state.face_identity_service.face_identity_review_pairs(project_id)
        return {**summary, "pairs": pairs}
    except PermissionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Project not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/projects/{project_id}/face-identity-review/pairs")
def list_face_identity_review_pairs(project_id: str, request: Request) -> list[dict]:
    if project_id != request.app.state.project_id:
        raise HTTPException(status_code=404, detail="Project not found")
    try:
        return request.app.state.face_identity_service.face_identity_review_pairs(project_id)
    except PermissionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Project not found") from exc


@router.put("/projects/{project_id}/face-identity-review/pairs/{pair_id}")
def label_face_identity_review_pair(
    project_id: str,
    pair_id: int,
    payload: FaceIdentityPairLabelRequest,
    request: Request,
) -> dict:
    if project_id != request.app.state.project_id:
        raise HTTPException(status_code=404, detail="Project not found")
    try:
        result = request.app.state.face_identity_service.label_face_identity_review_pair(
            project_id,
            pair_id,
            payload.label,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Project not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if result is None:
        raise HTTPException(status_code=404, detail="Face pair not found")
    return result


@router.post("/models/{model_id}/install")
def install_model(model_id: str, payload: ModelInstallRequest, request: Request) -> dict:
    try:
        return request.app.state.model_asset_service.install_asset(
            model_id,
            approved=payload.approved,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Model asset not found: {model_id}") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=502, detail=f"Model download failed: {exc}") from exc


@router.post("/models/{model_id}/verify")
def verify_model(model_id: str, payload: ModelVerifyRequest, request: Request) -> dict:
    try:
        return request.app.state.model_asset_service.verify_asset(
            model_id,
            approved_sha256=payload.approved_sha256,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Model asset not found: {model_id}") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=422, detail=f"Model verification failed: {exc}") from exc


@router.get("/projects/{project_id}/events")
async def project_events(project_id: str, request: Request, once: bool = False) -> StreamingResponse:
    if project_id != request.app.state.project_id:
        raise HTTPException(status_code=404, detail="Project not found")

    async def stream():
        last_payload: str | None = None
        while not await request.is_disconnected():
            snapshot = request.app.state.progress_service.snapshot(project_id)
            if snapshot is None:
                yield "event: error\ndata: {\"detail\":\"Project not found\"}\n\n"
                return
            payload = json.dumps(snapshot, ensure_ascii=False, sort_keys=True)
            if payload != last_payload:
                yield f"event: progress\ndata: {payload}\n\n"
                last_payload = payload
                if once:
                    return
            await asyncio.sleep(1.0)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/projects/{project_id}/jobs")
def enqueue_job(project_id: str, payload: EnqueueJobRequest, request: Request) -> dict:
    if project_id != request.app.state.project_id:
        raise HTTPException(status_code=404, detail="Project not found")
    try:
        job = request.app.state.progress_service.enqueue_stage(
            project_id,
            payload.job_type,
            {
                "profile_id": payload.profile_id,
                "performance_profile": payload.performance_profile,
                "analysis_options": payload.analysis_options,
            },
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"job_id": job.id, "job_type": job.job_type, "status": job.status}


@router.post("/projects/{project_id}/files/{image_id}/retry")
def retry_file(project_id: str, image_id: int, request: Request) -> dict:
    if project_id != request.app.state.project_id:
        raise HTTPException(status_code=404, detail="Project not found")
    try:
        job = request.app.state.progress_service.retry_file(project_id, image_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Image not found") from exc
    return {"job_id": job.id, "job_type": job.job_type, "status": job.status}


@router.put("/projects/{project_id}/images/{image_id}/review-label")
def update_review_label(
    project_id: str,
    image_id: int,
    payload: MomentReviewLabelRequest,
    request: Request,
) -> dict:
    if project_id != request.app.state.project_id:
        raise HTTPException(status_code=404, detail="Project not found")
    try:
        return request.app.state.feedback_service.set_moment_review_label(
            project_id,
            payload.moment_id,
            image_id,
            payload.label,
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.put("/projects/{project_id}/images/{image_id}/decision")
def update_image_decision(
    project_id: str,
    image_id: int,
    payload: ImageDecisionRequest,
    request: Request,
) -> dict:
    if project_id != request.app.state.project_id:
        raise HTTPException(status_code=404, detail="Project not found")
    try:
        request.app.state.feedback_service.set_review_decision(
            project_id,
            image_id,
            payload.decision,
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail="Image not found") from exc
    return {
        "image_id": image_id,
        "decision": None if payload.decision == "undecided" else payload.decision,
    }


@router.post("/jobs/{job_id}/{action}")
def control_job(job_id: str, action: Literal["pause", "resume", "cancel"], request: Request) -> dict:
    result = request.app.state.progress_service.control_job(request.app.state.project_id, job_id, action)
    if result is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return result


@router.get("/jobs/{job_id}")
def job_status(job_id: str, request: Request) -> dict:
    result = request.app.state.compatibility_service.job_status(job_id)
    if result is None or result["project_id"] != request.app.state.project_id:
        raise HTTPException(status_code=404, detail="Job not found")
    return result


@router.get("/images/{image_id}/why")
def image_why(image_id: int, request: Request, profile_id: str = "general") -> dict:
    result = request.app.state.progress_service.image_why(request.app.state.project_id, image_id, profile_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Image not found")
    return result


@router.put("/projects/{project_id}/folders/{folder_rel:path}/override")
def folder_override(
    project_id: str,
    folder_rel: str,
    payload: FolderOverrideRequest,
    request: Request,
) -> dict:
    if project_id != request.app.state.project_id:
        raise HTTPException(status_code=404, detail="Project not found")
    try:
        request.app.state.progress_service.set_folder_override(project_id, folder_rel, payload.strategy)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Folder profile not found") from exc
    return {"folder_rel": folder_rel, "user_override": payload.strategy}


@router.put("/projects/{project_id}/proxy-profile")
def update_proxy_profile(
    project_id: str,
    payload: ProxyProfileRequest,
    request: Request,
) -> dict:
    if project_id != request.app.state.project_id:
        raise HTTPException(status_code=404, detail="Project not found")
    try:
        proxy_settings = request.app.state.progress_service.set_proxy_profile(
            project_id,
            payload.profile,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Project not found") from exc
    return {
        "proxy_settings": proxy_settings,
        "message": "Run Scan, then Preprocess, to apply this profile to existing images.",
    }


@router.post("/projects/{project_id}/export")
def export_project(project_id: str, payload: ExportV2Request, request: Request) -> dict:
    if project_id != request.app.state.project_id:
        raise HTTPException(status_code=404, detail="Project not found")
    return request.app.state.export_service.export(
        payload.mode,
        filename_format=payload.filename_format,
    )


__all__ = ["router"]