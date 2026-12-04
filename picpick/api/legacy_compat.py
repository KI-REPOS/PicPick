from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel

router = APIRouter()


class PickRequest(BaseModel):
    id: int
    v: Literal[0, 1] | None = None


class ExportRequest(BaseModel):
    mode: Literal["hardlink", "copy"] = "hardlink"


@router.get("/")
def index(request: Request) -> FileResponse:
    page = (
        request.app.state.studio_index
        if request.app.state.landing_ui
        else request.app.state.web_index
    )
    return FileResponse(page, media_type="text/html; charset=utf-8")


@router.get("/classic")
def classic_review(request: Request) -> FileResponse:
    return FileResponse(request.app.state.web_index, media_type="text/html; charset=utf-8")


@router.get("/api/clusters")
def clusters(request: Request) -> list[list[dict]]:
    return request.app.state.compatibility_service.clusters()


@router.get("/api/faces/{image_id}")
def faces(image_id: int, request: Request) -> list[dict]:
    result = request.app.state.compatibility_service.faces(image_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Image not found")
    return result


@router.get("/img/{kind}/{image_id}")
def image(kind: str, image_id: int, request: Request) -> FileResponse:
    if kind not in {"thumb", "proxy", "full"}:
        raise HTTPException(status_code=404, detail="Image kind not found")
    path: Path | None = request.app.state.compatibility_service.media_path(kind, image_id)
    if path is None:
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(path, headers={"Cache-Control": "public, max-age=86400"})


@router.post("/api/pick")
def pick(payload: PickRequest, request: Request) -> dict[str, bool]:
    try:
        request.app.state.feedback_service.set_decision(
            request.app.state.project_id,
            payload.id,
            payload.v,
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail="Image not found") from exc
    return {"ok": True}


@router.post("/api/export")
def export(payload: ExportRequest, request: Request) -> dict:
    return request.app.state.export_service.export(payload.mode)


__all__ = ["router", "PickRequest", "ExportRequest"]