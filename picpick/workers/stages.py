from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from picpick.ai.model_paths import model_file_names, resolve_model_file
from picpick.ai.embeddings import OpenCLIPEmbeddingModel
from picpick.ai.face import MediaPipeFaceLandmarker, OpenCVFaceDetector, allow_identity_checks
from picpick.ai.face.identity import (
    DETECTOR_MODEL_ID,
    OpenCVSFaceIdentityAnalyzer,
    merge_face_quality,
)
from picpick.ai.quality import (
    AestheticQualityAnalyzer,
    NIMATechnicalAnalyzer,
    TechnicalQualityDiagnostics,
)
from picpick.ai.registry import get_model_manifest
from picpick.core.organization.organizer import Organizer
from picpick.core.ingestion.scanner import LibraryScanner
from picpick.core.probing.folder import FolderProfiler
from picpick.core.preprocessing import DerivativeBuilder
from picpick.core.ranking.ranker import Ranker
from picpick.core.curation.mmr import AlbumCurator
from picpick.core.face_identity.service import FaceIdentityService
from picpick.core.similarity.service import SimilarityService
from picpick.database.connection import create_connection
from picpick.database.repositories.duplicate_runs import DuplicateRunRepository
from picpick.database.repositories.intelligence import IntelligenceRepository
from picpick.database.repositories.review import ReviewRepository


def _model_input_path(image_row: dict[str, Any], cache_path: Path) -> Path:
    relative_proxy = image_row.get("proxy_relative_path")
    if isinstance(relative_proxy, str) and relative_proxy:
        proxy_path = cache_path / relative_proxy
        if proxy_path.is_file():
            return proxy_path
        raise FileNotFoundError(f"Preprocess image {image_row['id']} before model analysis")
    if image_row.get("proxy_strategy") == "use_as_is":
        source_path = Path(image_row["canonical_path"])
        if source_path.is_file():
            return source_path
    raise FileNotFoundError(f"Preprocess image {image_row['id']} before model analysis")


def _aesthetic_model_provenance(
    manifest: dict[str, Any],
    result: dict[str, Any],
) -> dict[str, Any]:
    return {
        "registry_id": manifest["id"],
        "model_id": result.get("model", manifest["id"]),
        "model_version": manifest.get("version"),
        "checksum_sha256": manifest.get("checksum_sha256"),
        "checksum_verification": (
            "registry_expected" if manifest.get("checksum_sha256") else "unverified"
        ),
        "commercial_use_status": manifest.get("commercial_use_status", "unverified"),
        "flags": result.get("flags", []),
        "evidence": result.get("evidence", {}),
        "provisional": True,
    }


class StageHandler(Protocol):
    def run(self, *, project_id: str, **kwargs: Any) -> dict[str, Any]:
        ...


class DummyEmbedHandler:
    def run(self, *, project_id: str, **kwargs: Any) -> dict[str, Any]:
        return {"status": "ok", "project_id": project_id, "stage": "embed"}


class DummyAnalyzeHandler:
    def run(self, *, project_id: str, **kwargs: Any) -> dict[str, Any]:
        return {"status": "ok", "project_id": project_id, "stage": "analyze"}


class EmbedStageHandler:
    def __init__(self, db_path: str, *, batch_size: int = 64) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.db_path = Path(db_path)
        self.batch_size = batch_size

    def run(self, *, project_id: str, **kwargs: Any) -> dict[str, Any]:
        repository = IntelligenceRepository(self.db_path)
        project_images = repository.list_project_images(project_id)
        image_ids = kwargs.get("image_ids")
        if image_ids is None:
            image_ids = [int(image["id"]) for image in project_images]
        image_by_id = {int(image["id"]): image for image in project_images}
        progress_callback = kwargs.get("progress_callback")
        total = len(image_ids)
        if progress_callback is not None and not progress_callback(0, total):
            return {"status": "interrupted", "stage": "embed", "project_id": project_id, "embedded": 0}
        if not total:
            return {"status": "ok", "stage": "embed", "project_id": project_id, "embedded": 0, "summary": {"total": 0, "skipped": 0, "failed": 0}}

        model = OpenCLIPEmbeddingModel(project_cache_path=self.db_path.parent)
        model.ensure_loaded()
        manifest = get_model_manifest(model.model_id)
        if model.checkpoint_path is None:
            raise RuntimeError("OpenCLIP checkpoint did not resolve to a local file")
        repository.ensure_model_registered(manifest, local_path=model.checkpoint_path)

        pending: list[tuple[int, Path]] = []
        for image_id in image_ids:
            normalized_id = int(image_id)
            image_row = image_by_id.get(normalized_id)
            if image_row is None:
                continue
            thumbnail_path = self.db_path.parent / "thumbs" / f"{normalized_id:05d}.jpg"
            if thumbnail_path.is_file():
                pending.append((normalized_id, thumbnail_path))
            elif image_row.get("proxy_strategy") == "use_as_is":
                pending.append((normalized_id, Path(image_row["canonical_path"])))
            else:
                raise FileNotFoundError(f"Preprocess image {normalized_id} before embedding")

        embedded = 0
        for offset in range(0, len(pending), self.batch_size):
            batch = pending[offset : offset + self.batch_size]
            vectors = model.embed_many([path for _, path in batch])
            repository.upsert_embeddings(
                [(image_id, vector) for (image_id, _), vector in zip(batch, vectors)],
                model.model_id,
                f"{manifest['version']}-openai",
                "clip-v1-squash-224",
                dtype="float16",
                normalized=True,
            )
            embedded += len(batch)
            if progress_callback is not None and not progress_callback(embedded, total):
                return {"status": "interrupted", "stage": "embed", "project_id": project_id, "embedded": embedded}
        return {
            "status": "ok",
            "stage": "embed",
            "project_id": project_id,
            "embedded": embedded,
            "mode": "openclip",
            "summary": {"total": embedded, "skipped": max(0, total - embedded), "failed": 0},
        }


class AestheticStageHandler:
    def __init__(self, db_path: str) -> None:
        self.db_path = db_path

    def run(self, *, project_id: str, **kwargs: Any) -> dict[str, Any]:
        repository = IntelligenceRepository(self.db_path)
        project_images = repository.list_project_images(project_id)
        image_ids = kwargs.get("image_ids")
        if image_ids is None:
            image_ids = [int(image["id"]) for image in project_images]
        image_by_id = {int(image["id"]): image for image in project_images}
        progress_callback = kwargs.get("progress_callback")
        total = len(image_ids)

        manifest = get_model_manifest("aesthetic_head")
        file_names = model_file_names("aesthetic_head", manifest)
        checkpoint = (
            resolve_model_file(
                "aesthetic_head",
                file_names[0],
                project_cache_path=Path(self.db_path).parent,
            )
            if file_names
            else None
        )
        if checkpoint is not None:
            repository.ensure_model_registered(manifest, local_path=checkpoint)
            aesthetic_analyzer = AestheticQualityAnalyzer(
                project_cache_path=Path(self.db_path).parent
            )
        else:
            aesthetic_analyzer = None
        technical_diagnostics = TechnicalQualityDiagnostics()
        nima_manifest = get_model_manifest("nima_mobilenet_technical")
        nima_file_names = model_file_names("nima_mobilenet_technical", nima_manifest)
        nima_checkpoint = (
            resolve_model_file(
                "nima_mobilenet_technical",
                nima_file_names[0],
                project_cache_path=Path(self.db_path).parent,
            )
            if nima_file_names
            else None
        )
        nima = (
            NIMATechnicalAnalyzer(
                project_cache_path=Path(self.db_path).parent,
                model_path=nima_checkpoint,
            )
            if nima_checkpoint is not None
            else None
        )
        signals_by_image: dict[int, dict[str, Any]] = {}
        unavailable: list[dict[str, Any]] = []
        analyzed = 0
        technical_model_scored = 0
        if progress_callback is not None and not progress_callback(0, total):
            return {
                "status": "interrupted",
                "stage": "quality",
                "project_id": project_id,
                "analyzed": 0,
            }
        for index, image_id in enumerate(image_ids):
            normalized_id = int(image_id)
            image_row = image_by_id.get(normalized_id)
            if image_row is None:
                continue
            image_path = _model_input_path(image_row, Path(self.db_path).parent)
            technical_result = technical_diagnostics.analyze(image_path)
            nima_result = (
                nima.analyze(image_path)
                if nima is not None
                else {
                    "score": None,
                    "flags": ["nima_technical_model_unavailable"],
                    "evidence": {},
                    "model": "nima_mobilenet_technical",
                }
            )
            technical_score = nima_result.get("score")
            if technical_score is not None:
                technical_model_scored += 1
            aesthetic_result = (
                aesthetic_analyzer.analyze(image_path)
                if aesthetic_analyzer is not None
                else {
                    "score": None,
                    "flags": ["aesthetic_checkpoint_not_installed"],
                    "evidence": {},
                    "model": "aesthetic_head",
                }
            )
            aesthetic_score = aesthetic_result.get("score")
            signals_by_image[normalized_id] = {
                "technical_diagnostics": technical_result,
                "technical": (
                    None if technical_score is None else float(technical_score)
                ),
                "aesthetic": (
                    None if aesthetic_score is None else float(aesthetic_score)
                ),
                "aesthetic_model": 1.0 if aesthetic_score is not None else None,
                "model_evidence": {
                    **(
                        {
                            "technical": {
                                "registry_id": nima.model_id,
                                "model": nima_result.get("model"),
                                "checksum_sha256": (
                                    nima_result.get("evidence", {}).get("checksum_sha256")
                                ),
                                "checksum_verification": "registry_observed",
                                "license_id": None,
                                "commercial_use_status": "unverified",
                                "provisional": True,
                            }
                        }
                        if technical_score is not None
                        else {}
                    ),
                    **(
                        {
                            "aesthetic": _aesthetic_model_provenance(
                                manifest, aesthetic_result
                            )
                        }
                        if aesthetic_analyzer is not None
                        else {}
                    ),
                },
                "provisional": True,
            }
            if technical_score is None:
                unavailable.append(
                    {
                        "image_id": normalized_id,
                        "reason": "nima_technical_model_unavailable",
                        "diagnostics_available": any(
                            value is not None
                            for value in technical_result["measurements"].values()
                        ),
                        "flags": nima_result.get("flags", []),
                    }
                )
            if aesthetic_score is None:
                unavailable.append(
                    {
                        "image_id": normalized_id,
                        "reason": (
                            "aesthetic_checkpoint_not_installed"
                            if aesthetic_analyzer is None
                            else "aesthetic_model_unavailable"
                        ),
                        "flags": aesthetic_result.get("flags", []),
                    }
                )
            analyzed += 1
            if progress_callback is not None and (
                (index + 1) % 10 == 0 or index + 1 == total
            ):
                if not progress_callback(index + 1, total):
                    return {
                        "status": "interrupted",
                        "stage": "quality",
                        "project_id": project_id,
                        "analyzed": analyzed,
                    }

        Ranker(self.db_path).score(
            image_ids,
            profile_id=str(kwargs.get("profile_id", "general")),
            signals_by_image=signals_by_image,
            profile_weights=kwargs.get("profile_weights"),
        )
        return {
            "status": "partial" if unavailable else "ok",
            "stage": "quality",
            "project_id": project_id,
            "analyzed": analyzed,
            "technical_model_scored": technical_model_scored,
            "unavailable": unavailable,
            "summary": {
                "total": analyzed,
                "skipped": max(0, total - analyzed),
                "failed": 0,
                "unavailable": len(unavailable),
            },
        }


class FaceStageHandler:
    def __init__(self, db_path: str) -> None:
        self.db_path = db_path

    def run(self, *, project_id: str, **kwargs: Any) -> dict[str, Any]:
        repository = IntelligenceRepository(self.db_path)
        project_images = repository.list_project_images(project_id)
        image_ids = kwargs.get("image_ids")
        if image_ids is None:
            image_ids = [int(image["id"]) for image in project_images]
        image_by_id = {int(image["id"]): image for image in project_images}
        progress_callback = kwargs.get("progress_callback")
        total = len(image_ids)
        project_settings = kwargs.get("project_settings", {})
        if not isinstance(project_settings, dict):
            raise TypeError("project_settings must be a dictionary")
        if not bool(project_settings.get("face_detection_enabled", False)):
            return {
                "status": "skipped",
                "stage": "faces",
                "project_id": project_id,
                "analyzed": 0,
                "reason": "Face detection is disabled for this project",
                "summary": {"total": 0, "skipped": total, "failed": 0},
            }
        if total == 0:
            return {
                "status": "ok",
                "stage": "faces",
                "project_id": project_id,
                "analyzed": 0,
                "faces": 0,
                "identity_groups": 0,
                "summary": {"total": 0, "skipped": 0, "failed": 0},
            }
        face_quality_enabled = bool(project_settings.get("face_quality_enabled", False))
        face_identity_enabled = allow_identity_checks(project_settings)
        settings_repository = ReviewRepository(self.db_path)
        if face_identity_enabled:
            current_settings = settings_repository.get_project_settings(project_id)
            if not current_settings.get("face_identity_enabled", False):
                return {
                    "status": "skipped",
                    "stage": "faces",
                    "project_id": project_id,
                    "analyzed": 0,
                    "reason": "Face identity matching was disabled before analysis started",
                    "summary": {"total": 0, "skipped": total, "failed": 0},
                }
        face_model_id = (
            DETECTOR_MODEL_ID
            if face_identity_enabled
            else "mediapipe_face_landmarker" if face_quality_enabled else "opencv_haar_face"
        )
        landmarker = MediaPipeFaceLandmarker() if face_quality_enabled else None
        if landmarker is not None:
            repository.ensure_model_registered(
                landmarker.verified_manifest,
                local_path=landmarker.model_path,
            )
        identity_analyzer = OpenCVSFaceIdentityAnalyzer() if face_identity_enabled else None
        if identity_analyzer is not None:
            repository.ensure_model_registered(
                identity_analyzer.detector_manifest,
                local_path=identity_analyzer.detector_path,
            )
            repository.ensure_model_registered(
                identity_analyzer.recognizer_manifest,
                local_path=identity_analyzer.recognizer_path,
            )
        else:
            if landmarker is None:
                manifest = get_model_manifest(face_model_id)
                repository.ensure_model_registered(manifest, local_path="opencv")

        detector_cache = Path(self.db_path).parent / "models" / "opencv_haar_face"
        thread_state = threading.local()
        detections: dict[int, list[dict[str, Any]]] = {}
        identity_failures: set[int] = set()
        skipped_images: set[int] = set()
        jobs: list[tuple[int, str]] = []
        for image_id in image_ids:
            normalized_id = int(image_id)
            image_row = image_by_id.get(normalized_id)
            if image_row is not None:
                input_path = _model_input_path(image_row, Path(self.db_path).parent)
                jobs.append((normalized_id, str(input_path)))

        analyzed = 0
        worker_count = 1 if landmarker is not None or identity_analyzer is not None else min(6, len(jobs))
        try:
            if worker_count:
                def analyze_job(job: tuple[int, str]) -> tuple[int, dict[str, Any]]:
                    if identity_analyzer is not None:
                        result = identity_analyzer.analyze(job[1])
                        if landmarker is not None and result.get("status") == "ok":
                            quality_result = landmarker.analyze(job[1])
                            result["faces"] = merge_face_quality(
                                list(result.get("faces", [])),
                                list(quality_result.get("faces", [])),
                            )
                        return job[0], result
                    if landmarker is not None:
                        return job[0], landmarker.analyze(job[1])
                    detector = getattr(thread_state, "detector", None)
                    if detector is None:
                        detector = OpenCVFaceDetector(detector_cache)
                        thread_state.detector = detector
                    return job[0], detector.analyze(
                        job[1],
                        include_quality=face_quality_enabled,
                    )

                with ThreadPoolExecutor(max_workers=worker_count) as pool:
                    results = pool.map(analyze_job, jobs)
                    for index, (normalized_id, result) in enumerate(results, start=1):
                        if face_identity_enabled:
                            current_settings = settings_repository.get_project_settings(project_id)
                            if not current_settings.get("face_identity_enabled", False):
                                return {
                                    "status": "skipped",
                                    "stage": "faces",
                                    "project_id": project_id,
                                    "analyzed": analyzed,
                                    "reason": "Face identity matching was disabled during analysis",
                                    "summary": {"total": 0, "skipped": total, "failed": 0},
                                }
                        detections[normalized_id] = list(result.get("faces", []))
                        if result.get("status") == "skipped":
                            skipped_images.add(normalized_id)
                        if int(result.get("identity_failures", 0) or 0) > 0:
                            identity_failures.add(normalized_id)
                        analyzed += 1
                        if progress_callback is not None and (index % 25 == 0 or index == len(jobs)):
                            if not progress_callback(index, total):
                                return {"status": "interrupted", "stage": "faces", "project_id": project_id, "analyzed": analyzed}
        finally:
            if landmarker is not None:
                landmarker.close()

        try:
            faces = repository.replace_face_detections(
                project_id,
                detections,
                detector_model_id=face_model_id,
                require_identity_opt_in=face_identity_enabled,
            )
            identity_groups = (
                FaceIdentityService(self.db_path).assign_project_faces(project_id)
                if face_identity_enabled
                else 0
            )
        except PermissionError as exc:
            return {
                "status": "skipped",
                "stage": "faces",
                "project_id": project_id,
                "analyzed": analyzed,
                "reason": str(exc),
                "summary": {"total": 0, "skipped": total, "failed": 0},
            }
        failed_count = len(identity_failures)
        skipped_count = max(0, total - analyzed) + len(skipped_images)
        return {
            "status": "partial" if failed_count or skipped_count else "ok",
            "stage": "faces",
            "project_id": project_id,
            "analyzed": analyzed,
            "faces": faces,
            "identity_groups": identity_groups,
            "summary": {"total": analyzed, "skipped": skipped_count, "failed": failed_count},
        }


class AnalyzeStageHandler:
    def __init__(self, db_path: str) -> None:
        self.db_path = db_path

    def run(self, *, project_id: str, **kwargs: Any) -> dict[str, Any]:
        repository = IntelligenceRepository(self.db_path)
        project_images = repository.list_project_images(project_id)
        image_ids = kwargs.get("image_ids")
        if image_ids is None:
            image_ids = [int(image["id"]) for image in project_images]
        image_by_id = {int(image["id"]): image for image in project_images}
        signals_by_image: dict[int, dict[str, Any]] = {}
        analyzer = AestheticQualityAnalyzer(project_cache_path=Path(self.db_path).parent)
        for image_id in image_ids:
            image_row = image_by_id.get(int(image_id))
            if image_row is None:
                continue
            path = _model_input_path(image_row, Path(self.db_path).parent)
            quality_result = analyzer.analyze(path)
            signals: dict[str, Any] = {
                "aesthetic": None,
                "provisional": True,
            }
            if quality_result.get("score") is not None:
                signals["aesthetic"] = float(np.clip(quality_result["score"], 0.0, 1.0))
                signals["aesthetic_model"] = 1.0
                signals["model_evidence"] = {
                    "aesthetic": _aesthetic_model_provenance(
                        get_model_manifest("aesthetic_head"),
                        quality_result,
                    )
                }
                signals["provisional"] = True
            signals_by_image[int(image_id)] = signals
        return {"status": "ok", "project_id": project_id, "stage": "analyze", "signals_by_image": signals_by_image}


class ScanStageHandler:
    def __init__(self, db_path: str) -> None:
        self.db_path = db_path

    def run(self, *, project_id: str, root: str, **kwargs: Any) -> dict[str, Any]:
        summary = LibraryScanner(self.db_path).scan(root, project_id)
        return {
            "status": "ok",
            "stage": "scan",
            "project_id": project_id,
            "summary": {
                "new": summary.new,
                "changed": summary.changed,
                "missing": summary.missing,
                "unchanged": summary.unchanged,
                "skipped": summary.skipped,
                "total": summary.total,
            },
        }


class ProbeStageHandler:
    def __init__(self, db_path: str) -> None:
        self.db_path = db_path

    def run(self, *, project_id: str, root: str, **kwargs: Any) -> dict[str, Any]:
        profiles = FolderProfiler(self.db_path).probe_folder(root, project_id=project_id)
        return {"status": "ok", "stage": "probe", "project_id": project_id, "profiles": profiles}


class PreprocessStageHandler:
    def __init__(self, db_path: str, cache_dir: str | None = None) -> None:
        self.db_path = db_path
        self.cache_dir = cache_dir

    def run(self, *, project_id: str, root: str, **kwargs: Any) -> dict[str, Any]:
        if not root:
            raise ValueError("root required for preprocess stage")
        builder = DerivativeBuilder(self.db_path, self.cache_dir)
        retry_image_id = kwargs.get("retry_image_id")
        with create_connection(self.db_path) as conn:
            if retry_image_id is None:
                rows = conn.execute(
                    "SELECT id, canonical_path, proxy_strategy FROM images WHERE project_id=? ORDER BY id",
                    (project_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id, canonical_path, proxy_strategy FROM images WHERE project_id=? AND id=? ORDER BY id",
                    (project_id, int(retry_image_id)),
                ).fetchall()
                if not rows:
                    raise FileNotFoundError(f"Image {retry_image_id} not found")
        results = []
        progress_callback = kwargs.get("progress_callback")
        for index, row in enumerate(rows):
            if progress_callback is not None and not progress_callback(index, len(rows)):
                break
            result = builder.build_for_image(int(row["id"]), row["canonical_path"])
            results.append(result)
            if progress_callback is not None and not progress_callback(index + 1, len(rows)):
                break
        return {"status": "ok", "stage": "preprocess", "project_id": project_id, "results": results}


class ClusterStageHandler:
    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        self.duplicate_runs = DuplicateRunRepository(db_path)

    def run(self, *, project_id: str, **kwargs: Any) -> dict[str, Any]:
        repository = IntelligenceRepository(self.db_path)
        organizer = Organizer(self.db_path)
        events = organizer.build_events(
            project_id,
            gap_seconds=float(kwargs.get("event_gap_seconds", 4 * 60 * 60)),
        )
        moment_count = 0
        for event_id in sorted(set(events["image_to_event"].values())):
            result = organizer.build_moments(
                event_id,
                burst_gap_seconds=float(kwargs.get("moment_gap_seconds", 12.0)),
            )
            moment_count += int(result["groups_created"])

        similarity = SimilarityService(self.db_path)
        image_count = len(repository.list_project_images(project_id))
        run_id = self.duplicate_runs.create(
            project_id,
            image_count,
            str(kwargs["job_id"]) if kwargs.get("job_id") else None,
        )
        try:
            exact_groups = similarity.find_exact_duplicates(project_id)
            exact_errors = list(similarity.last_errors)
            self.duplicate_runs.complete_stage(
                run_id,
                "exact",
                len(exact_groups),
                exact_errors,
                final_stage=False,
            )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            self.duplicate_runs.fail_stage(run_id, "exact", error)
            raise

        try:
            near_groups = similarity.find_near_duplicates(
                project_id,
                threshold=float(kwargs.get("near_duplicate_threshold", 0.14)),
            )
            near_errors = list(similarity.last_errors)
            self.duplicate_runs.complete_stage(
                run_id,
                "near",
                len(near_groups),
                near_errors,
                final_stage=True,
            )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            self.duplicate_runs.fail_stage(run_id, "near", error)
            raise

        return {
            "status": "ok",
            "stage": "cluster",
            "project_id": project_id,
            "events": events["groups_created"],
            "moments": moment_count,
            "exact_duplicate_groups": len(exact_groups),
            "near_duplicate_groups": len(near_groups),
            "duplicate_run_id": run_id,
            "duplicate_errors": {
                "exact": exact_errors,
                "near": near_errors,
            },
            "summary": {
                "total": image_count,
                "skipped": 0,
                "failed": len(exact_errors) + len(near_errors),
            },
        }


class ScoreStageHandler:
    def __init__(self, db_path: str) -> None:
        self.db_path = db_path

    def run(self, *, project_id: str, **kwargs: Any) -> dict[str, Any]:
        repository = IntelligenceRepository(self.db_path)
        project_images = repository.list_project_images(project_id)
        image_ids = kwargs.get("image_ids")
        if image_ids is None:
            image_ids = [int(image["id"]) for image in project_images]
        signals_by_image = kwargs.get("signals_by_image")
        progress_callback = kwargs.get("progress_callback")
        total = len(image_ids)
        if progress_callback is not None and not progress_callback(0, total):
            return {"status": "interrupted", "stage": "score", "project_id": project_id, "scores": []}
        profile_id = str(kwargs.get("profile_id", "general"))
        if signals_by_image is None:
            for index, image_id in enumerate(image_ids):
                if progress_callback is not None and ((index + 1) % 10 == 0 or index + 1 == total):
                    if not progress_callback(index + 1, total):
                        return {"status": "interrupted", "stage": "score", "project_id": project_id, "scores": []}
            signals_by_image = repository.get_saved_scoring_signals(image_ids, profile_id)
        elif progress_callback is not None and total == 0:
            progress_callback(0, 0)
        scores = Ranker(self.db_path).score(
            image_ids,
            profile_id=profile_id,
            signals_by_image=signals_by_image,
            profile_weights=kwargs.get("profile_weights"),
        )
        scored_ids = {int(score["image_id"]) for score in scores}
        unavailable = [
            {
                "image_id": int(score["image_id"]),
                "missing_components": score["explanation"].get(
                    "missing_weighted_components", []
                ),
            }
            for score in scores
            if score["score_type"] == "overall" and score["score"] is None
        ]
        return {
            "status": "partial" if unavailable else "ok",
            "stage": "score",
            "project_id": project_id,
            "scores": scores,
            "unavailable": unavailable,
            "summary": {
                "total": len(scored_ids),
                "skipped": max(0, total - len(scored_ids)) + len(unavailable),
                "failed": 0,
                "unavailable": len(unavailable),
            },
        }


class CurateStageHandler:
    def __init__(self, db_path: str) -> None:
        self.db_path = db_path

    def run(self, *, project_id: str, **kwargs: Any) -> dict[str, Any]:
        repository = IntelligenceRepository(self.db_path)
        moment_ids = repository.list_project_moment_ids(project_id)
        profile_id = str(kwargs.get("profile_id", "general"))
        profile = str(kwargs.get("performance_profile", "balanced"))
        target_count = {"fast": 100, "balanced": 300, "best": 600}.get(profile, 300)
        progress_callback = kwargs.get("progress_callback")
        if progress_callback is not None and not progress_callback(0, target_count):
            return {"status": "interrupted", "stage": "curate", "project_id": project_id, "selected": 0}

        selection = AlbumCurator(self.db_path).select(
            moment_ids,
            target_count,
            profile_id=profile_id,
            progress_callback=progress_callback,
        )
        selected_ids = [int(item["image_id"]) for item in selection]
        candidates_by_moment: dict[int, list[dict[str, Any]]] = {}
        for candidate in repository.get_album_candidates(moment_ids, profile_id):
            moment_id = candidate.get("moment_id")
            if moment_id is not None:
                candidates_by_moment.setdefault(int(moment_id), []).append(candidate)
        moment_recommendations: dict[int, dict[str, Any]] = {}
        moments_with_primary = 0
        for moment_id, candidates in candidates_by_moment.items():
            eligible = [
                candidate
                for candidate in candidates
                if candidate.get("ranking_eligible") is True
                and candidate.get("score") is not None
            ]
            eligible.sort(
                key=lambda candidate: (
                    -float(candidate["score"]),
                    int(candidate["id"]),
                )
            )
            if eligible:
                moments_with_primary += 1
            for rank, candidate in enumerate(eligible, start=1):
                moment_recommendations[int(candidate["id"])] = {
                    "role": "primary" if rank == 1 else "alternative",
                    "rank": rank,
                    "moment_id": moment_id,
                    "score": float(candidate["score"]),
                }
            eligible_ids = {int(candidate["id"]) for candidate in eligible}
            for candidate in candidates:
                image_id = int(candidate["id"])
                if image_id not in eligible_ids:
                    moment_recommendations[image_id] = {
                        "role": "unavailable",
                        "rank": None,
                        "moment_id": moment_id,
                        "score": None,
                    }

        saved = repository.save_recommendations(
            profile_id,
            selected_ids,
            moment_recommendations=moment_recommendations,
        )
        if progress_callback is not None:
            progress_callback(min(target_count, len(selected_ids)), target_count)
        return {
            "status": "partial" if moments_with_primary < len(moment_ids) else "ok",
            "stage": "curate",
            "project_id": project_id,
            "selected": saved,
            "moments_considered": len(moment_ids),
            "moments_with_primary": moments_with_primary,
            "moments_without_eligible_scores": len(moment_ids) - moments_with_primary,
            "summary": {
                "total": len(moment_ids),
                "skipped": len(moment_ids) - moments_with_primary,
                "failed": 0,
                "unavailable": len(moment_ids) - moments_with_primary,
            },
        }


class StageRunner:
    def __init__(self, queue: Any, handler: StageHandler) -> None:
        self.queue = queue
        self.handler = handler

    def run(self, *, project_id: str, job_type: str, **kwargs: Any) -> dict[str, Any]:
        job = self.queue.create_job(project_id=project_id, job_type=job_type, metadata=kwargs)
        self.queue.mark_running(job.id)
        try:
            result = self.handler.run(project_id=project_id, **kwargs)
            self.queue.mark_done(job.id, progress_current=1, progress_total=1, skipped=0, failed=0)
            return result
        except Exception as exc:  # pragma: no cover - handled by queue semantics
            self.queue.mark_failed(job.id, str(exc), progress_current=0)
            raise


__all__ = [
    "StageHandler",
    "DummyEmbedHandler",
    "DummyAnalyzeHandler",
    "EmbedStageHandler",
    "FaceStageHandler",
    "AestheticStageHandler",
    "AnalyzeStageHandler",
    "ScanStageHandler",
    "ProbeStageHandler",
    "PreprocessStageHandler",
    "ClusterStageHandler",
    "ScoreStageHandler",
    "CurateStageHandler",
    "StageRunner",
]
