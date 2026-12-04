from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from picpick.core.ranking.legacy import explain_score, stage_score
from picpick.core.ranking.ranker import Ranker
from picpick.ai.registry import get_model_manifest
from picpick.database.project_manifest import create_project_manifest
from picpick.core.ingestion.scanner import LibraryScanner
from picpick.database.repositories.compat import get_v2_clusters
from picpick.database.repositories.intelligence import IntelligenceRepository
from picpick.database.writer import shutdown_writer
from picpick.workers.queue import JobQueue
from picpick.workers.processor import PersistentStageWorker
from picpick.workers.stages import (
    DummyAnalyzeHandler,
    DummyEmbedHandler,
    EmbedStageHandler,
    AestheticStageHandler,
    FaceStageHandler,
    PreprocessStageHandler,
    ScoreStageHandler,
    CurateStageHandler,
    StageRunner,
)


def test_job_queue_recover_and_idempotent_skip(tmp_path: Path) -> None:
    db_path = tmp_path / "jobs.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE jobs (
                id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL,
                job_type TEXT NOT NULL,
                target_type TEXT,
                target_id TEXT,
                status TEXT NOT NULL,
                priority INTEGER NOT NULL DEFAULT 0,
                attempt_count INTEGER NOT NULL DEFAULT 0,
                max_attempts INTEGER NOT NULL DEFAULT 2,
                progress_current INTEGER NOT NULL DEFAULT 0,
                progress_total INTEGER,
                skipped_count INTEGER NOT NULL DEFAULT 0,
                failed_count INTEGER NOT NULL DEFAULT 0,
                started_at TEXT,
                completed_at TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                error_text TEXT,
                idempotency_key TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}'
            )
            """
        )
        conn.execute(
            "INSERT INTO jobs(id, project_id, job_type, target_type, target_id, status, priority, attempt_count, max_attempts, progress_current, progress_total, skipped_count, failed_count, started_at, completed_at, created_at, updated_at, error_text, idempotency_key, metadata_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "run-1",
                "proj-1",
                "scan",
                None,
                None,
                "running",
                1,
                0,
                2,
                0,
                None,
                0,
                0,
                "2026-01-01T00:00:00Z",
                None,
                "2026-01-01T00:00:00Z",
                "2026-01-01T00:00:00Z",
                None,
                "scan:abc",
                "{}",
            ),
        )
        conn.execute(
            "INSERT INTO jobs(id, project_id, job_type, priority, status, created_at, updated_at, idempotency_key, metadata_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("other-project", "proj-2", "score", 5, "queued", "2025-01-01T00:00:00Z", "2025-01-01T00:00:00Z", "score:other", "{}"),
        )
        conn.commit()

    queue = JobQueue(db_path)
    recovered = queue.recover_running_jobs()
    assert recovered == 1
    queued = queue.next_pending("proj-1")
    assert queued is not None and queued.status == "queued"
    assert queued.project_id == "proj-1"

    first = queue.create_job(project_id="proj-1", job_type="scan", input_fingerprint="abc")
    second = queue.create_job(project_id="proj-1", job_type="scan", input_fingerprint="abc")
    assert first.id == second.id


def test_face_signals_improve_subject_score_and_explanation(tmp_path: Path) -> None:
    manifest = create_project_manifest(
        tmp_path / "library",
        settings={
            "face_detection_enabled": True,
            "face_quality_enabled": True,
        },
    )
    db_path = manifest.cache_path / "picpick.db"
    image_path = tmp_path / "library" / "face.jpg"
    Image.new("RGB", (40, 40), (180, 180, 180)).save(image_path)
    LibraryScanner(db_path).scan(tmp_path / "library", manifest.id)
    from picpick.database.connection import create_connection
    with create_connection(db_path) as conn:
        row = conn.execute("SELECT id FROM images LIMIT 1").fetchone()
        actual_id = int(row["id"])

    repository = IntelligenceRepository(db_path)
    repository.ensure_model_registered(
        get_model_manifest("opencv_haar_face"),
        local_path="opencv",
    )
    repository.replace_face_detections(
        manifest.id,
        {actual_id: [{"b": [0.1, 0.1, 0.9, 0.9], "px": 40.0, "sharp": 0.8, "smile": 0.9, "emotion": "smiling"}]},
    )

    scores = Ranker(str(db_path)).score([actual_id])
    face_signals = repository.list_face_signals([actual_id])
    assert face_signals[actual_id]["face_count"] == 1
    assert face_signals[actual_id]["smile"] == [0.9]
    assert face_signals[actual_id]["model_ids"] == ["opencv_haar_face"]
    overall = next(score for score in scores if score["score_type"] == "overall")
    assert overall["explanation"]["provisional"] is True
    assert overall["explanation"]["model_evidence"]["subject"]["model_ids"] == [
        "opencv_haar_face"
    ]


def test_ranker_ignores_stored_face_data_when_detection_is_disabled(tmp_path: Path) -> None:
    manifest = create_project_manifest(tmp_path / "library")
    db_path = manifest.cache_path / "picpick.db"
    image_path = manifest.root / "face.jpg"
    Image.new("RGB", (40, 40), (180, 180, 180)).save(image_path)
    LibraryScanner(db_path).scan(manifest.root, manifest.id)
    with sqlite3.connect(db_path) as conn:
        image_id = int(conn.execute("SELECT id FROM images LIMIT 1").fetchone()[0])

    repository = IntelligenceRepository(db_path)
    repository.ensure_model_registered(
        get_model_manifest("opencv_haar_face"),
        local_path="opencv",
    )
    repository.replace_face_detections(
        manifest.id,
        {image_id: [{"b": [0.1, 0.1, 0.9, 0.9], "px": 32.0, "smile": 0.99}]},
    )
    scores = Ranker(str(db_path)).score([image_id])
    subject = next(item for item in scores if item["score_type"] == "subject")

    assert subject["explanation"]["face_evidence"]["available"] is False
    assert subject["explanation"]["model_evidence"] is None


def test_no_face_is_zero_subject_only_after_complete_face_analysis(tmp_path: Path) -> None:
    manifest = create_project_manifest(
        tmp_path / "library",
        settings={"face_detection_enabled": True},
    )
    db_path = manifest.cache_path / "picpick.db"
    image_path = manifest.root / "no-face.jpg"
    Image.new("RGB", (40, 40), (180, 180, 180)).save(image_path)
    LibraryScanner(db_path).scan(manifest.root, manifest.id)
    with sqlite3.connect(db_path) as conn:
        image_id = int(conn.execute("SELECT id FROM images LIMIT 1").fetchone()[0])

    signals = {
        image_id: {
            "technical": 0.7,
            "aesthetic": 0.8,
            "model_evidence": {
                "technical": {
                    "registry_id": "nima_mobilenet_technical",
                    "checksum_verification": "human_confirmed",
                }
            },
        }
    }
    before_face_analysis = Ranker(str(db_path)).score(
        [image_id],
        signals_by_image=signals,
    )
    assert next(
        score for score in before_face_analysis if score["score_type"] == "subject"
    )["score"] is None
    assert next(
        score for score in before_face_analysis if score["score_type"] == "overall"
    )["score"] is None

    queue = JobQueue(db_path)
    job = queue.create_job(
        project_id=manifest.id,
        job_type="faces",
        input_fingerprint="complete-no-face-analysis",
    )
    queue.mark_running(job.id)
    queue.mark_progress(
        job.id,
        progress_current=1,
        progress_total=1,
    )
    queue.mark_done(
        job.id,
        progress_current=1,
        progress_total=1,
    )

    after_face_analysis = Ranker(str(db_path)).score(
        [image_id],
        signals_by_image=signals,
    )
    subject = next(
        score for score in after_face_analysis if score["score_type"] == "subject"
    )
    overall = next(
        score for score in after_face_analysis if score["score_type"] == "overall"
    )
    assert subject["score"] == 0.0
    assert subject["explanation"]["face_evidence"]["face_count"] == 0
    assert "no faces detected" in subject["flags"]
    assert overall["score"] is not None
    assert overall["explanation"]["ranking_eligible"] is True


def test_face_stage_honors_switches_and_uses_proxy_input(
    tmp_path: Path,
    monkeypatch,
) -> None:
    manifest = create_project_manifest(tmp_path / "library")
    db_path = manifest.cache_path / "picpick.db"
    root = manifest.root
    image_path = root / "large.jpg"
    Image.new("RGB", (3200, 1800), (180, 180, 180)).save(image_path)
    LibraryScanner(db_path).scan(root, manifest.id)
    PreprocessStageHandler(str(db_path), str(manifest.cache_path)).run(
        project_id=manifest.id,
        root=str(root),
    )
    with sqlite3.connect(db_path) as conn:
        image_id = int(conn.execute("SELECT id FROM images LIMIT 1").fetchone()[0])

    calls: list[tuple[Path, bool]] = []

    class FakeDetector:
        def __init__(self, _cache_dir: Path) -> None:
            _ = _cache_dir

        def analyze(self, path: str, *, include_quality: bool) -> dict[str, object]:
            calls.append((Path(path), include_quality))
            return {"faces": []}

    monkeypatch.setattr("picpick.workers.stages.OpenCVFaceDetector", FakeDetector)
    handler = FaceStageHandler(str(db_path))
    disabled = handler.run(project_id=manifest.id, project_settings={})
    assert disabled["status"] == "skipped"
    assert calls == []

    result = handler.run(
        project_id=manifest.id,
        project_settings={
            "face_detection_enabled": True,
            "face_quality_enabled": False,
        },
        image_ids=[image_id],
    )
    assert result["status"] == "ok"
    assert calls == [
        (manifest.cache_path / "derivatives" / f"{image_id:05d}.jpg", False)
    ]


def test_aesthetic_stage_reports_unavailable_scores_without_fallback(
    tmp_path: Path,
    monkeypatch,
) -> None:
    root = tmp_path / "library"
    root.mkdir()
    Image.new("RGB", (40, 30), (100, 140, 180)).save(root / "sample.jpg")
    manifest = create_project_manifest(root)
    db_path = manifest.cache_path / "picpick.db"
    LibraryScanner(db_path).scan(root, manifest.id)
    with sqlite3.connect(db_path) as conn:
        image_id = int(conn.execute("SELECT id FROM images LIMIT 1").fetchone()[0])

    monkeypatch.setattr(
        "picpick.workers.stages.resolve_model_file",
        lambda *_args, **_kwargs: None,
    )
    result = AestheticStageHandler(str(db_path)).run(project_id=manifest.id)

    with sqlite3.connect(db_path) as conn:
        technical = conn.execute(
            "SELECT score, confidence, explanation_json FROM image_scores WHERE image_id=? AND score_type='technical'",
            (image_id,),
        ).fetchone()
        aesthetic = conn.execute(
            "SELECT score, explanation_json FROM image_scores WHERE image_id=? AND score_type='aesthetic'",
            (image_id,),
        ).fetchone()
    assert result["status"] == "partial"
    assert result["technical_model_scored"] == 0
    assert result["summary"]["failed"] == 0
    assert result["summary"]["unavailable"] == 2
    assert technical is not None and technical[0] is None
    assert technical[1] is None
    technical_explanation = json.loads(technical[2])
    assert technical_explanation["scoring_revision"] == 3
    diagnostics = technical_explanation["diagnostics"]
    assert diagnostics["evidence"]["kind"] == "deterministic_measurements"
    assert diagnostics["measurements"]["sharpness"] is not None
    assert aesthetic is not None
    assert aesthetic[0] is None
    assert json.loads(aesthetic[1])["provisional"] is True

    score_result = ScoreStageHandler(str(db_path)).run(project_id=manifest.id)

    with sqlite3.connect(db_path) as conn:
        rerun_technical = conn.execute(
            "SELECT score, explanation_json FROM image_scores WHERE image_id=? AND score_type='technical'",
            (image_id,),
        ).fetchone()
    assert score_result["status"] == "partial"
    assert rerun_technical is not None and rerun_technical[0] is None
    rerun_explanation = json.loads(rerun_technical[1])
    assert rerun_explanation["diagnostics"] == diagnostics


def test_curate_stage_persists_recommendations_without_decisions(tmp_path: Path) -> None:
    manifest = create_project_manifest(tmp_path / "library")
    db_path = manifest.cache_path / "picpick.db"
    root = tmp_path / "library"
    root.mkdir(exist_ok=True)
    for index in range(4):
        Image.new("RGB", (40, 40), (100 + index * 20, 100, 100)).save(root / f"curate-{index}.jpg")
    LibraryScanner(db_path).scan(root, manifest.id)

    with sqlite3.connect(db_path) as conn:
        ids = [int(row[0]) for row in conn.execute("SELECT id FROM images ORDER BY id").fetchall()]
        moments: dict[int, int] = {}
        for index, image_id in enumerate(ids):
            moment_index = index // 2
            moment_id = moments.get(moment_index)
            if moment_id is None:
                cursor = conn.execute(
                    "INSERT INTO moments(project_id,title,grouping_method,confidence,created_at) VALUES (?, 'test', 'time_gap', 1.0, '2026-01-01T00:00:00Z')",
                    (manifest.id,),
                )
                moment_id = int(cursor.lastrowid)
                moments[moment_index] = moment_id
            conn.execute(
                "INSERT INTO moment_images(moment_id,image_id,position) VALUES (?, ?, ?)",
                (moment_id, image_id, index % 2),
            )
            conn.execute(
                "INSERT INTO image_scores(image_id,profile_id,score_type,score,scope_type,scope_id,components_json,flags_json,explanation_json,created_at) VALUES (?, 'general', 'overall', ?, 'image', ?, '{}', '[]', ?, '2026-01-01T00:00:00Z')",
                (
                    image_id,
                    1.0 - index * 0.1,
                    image_id,
                    json.dumps({"scoring_revision": 3, "ranking_eligible": True}),
                ),
            )
        conn.commit()

    result = CurateStageHandler(str(db_path)).run(
        project_id=manifest.id,
        profile_id="general",
        performance_profile="fast",
    )

    with sqlite3.connect(db_path) as conn:
        selected = conn.execute("SELECT COUNT(*) FROM recommendations WHERE recommended=1").fetchone()[0]
        recommendations = {
            int(image_id): json.loads(reason_json)
            for image_id, reason_json in conn.execute(
                "SELECT image_id,reason_json FROM recommendations WHERE profile_id='general'"
            ).fetchall()
        }
        decisions = conn.execute("SELECT COUNT(*) FROM current_decisions").fetchone()[0]
    assert result["stage"] == "curate"
    assert result["selected"] == selected
    assert result["moments_with_primary"] == 2
    assert result["moments_without_eligible_scores"] == 0
    assert [recommendations[image_id]["role"] for image_id in ids] == [
        "primary",
        "alternative",
        "primary",
        "alternative",
    ]
    cluster_recommendations = {
        image["id"]: image["recommendation_role"]
        for cluster in get_v2_clusters(db_path, manifest.id)
        for image in cluster
    }
    assert [cluster_recommendations[image_id] for image_id in ids] == [
        "primary",
        "alternative",
        "primary",
        "alternative",
    ]
    assert decisions == 0


def test_curate_stage_withholds_moment_recommendation_without_eligible_scores(
    tmp_path: Path,
) -> None:
    root = tmp_path / "library"
    root.mkdir()
    Image.new("RGB", (40, 40), (100, 120, 140)).save(root / "unscored.jpg")
    manifest = create_project_manifest(root)
    db_path = manifest.cache_path / "picpick.db"
    LibraryScanner(db_path).scan(root, manifest.id)
    with sqlite3.connect(db_path) as conn:
        image_id = int(conn.execute("SELECT id FROM images LIMIT 1").fetchone()[0])
        cursor = conn.execute(
            """INSERT INTO moments(
                   project_id,title,grouping_method,created_at
               ) VALUES (?, 'test', 'time_gap', '2026-01-01T00:00:00Z')""",
            (manifest.id,),
        )
        moment_id = int(cursor.lastrowid)
        conn.execute(
            "INSERT INTO moment_images(moment_id,image_id,position) VALUES (?, ?, 0)",
            (moment_id, image_id),
        )
        conn.commit()

    result = CurateStageHandler(str(db_path)).run(project_id=manifest.id)

    with sqlite3.connect(db_path) as conn:
        recommended = conn.execute(
            "SELECT recommended FROM recommendations WHERE image_id=? AND profile_id='general'",
            (image_id,),
        ).fetchone()
        decisions = int(conn.execute("SELECT COUNT(*) FROM current_decisions").fetchone()[0])
    assert result["status"] == "partial"
    assert result["moments_with_primary"] == 0
    assert result["moments_without_eligible_scores"] == 1
    assert recommended == (0,)
    assert decisions == 0


def test_score_rerun_preserves_verified_technical_model_evidence_and_moment_recommendations(
    tmp_path: Path,
) -> None:
    root = tmp_path / "library"
    root.mkdir()
    for index in range(2):
        Image.new("RGB", (40, 40), (100 + index * 20, 120, 140)).save(
            root / f"scored-{index}.jpg"
        )
    manifest = create_project_manifest(root)
    db_path = manifest.cache_path / "picpick.db"
    LibraryScanner(db_path).scan(root, manifest.id)

    with sqlite3.connect(db_path) as conn:
        image_ids = [
            int(row[0])
            for row in conn.execute("SELECT id FROM images ORDER BY id").fetchall()
        ]
        moment_id = int(
            conn.execute(
                """INSERT INTO moments(
                       project_id, title, grouping_method, created_at
                   ) VALUES (?, 'test', 'time_gap', '2026-01-01T00:00:00Z')
                   RETURNING id""",
                (manifest.id,),
            ).fetchone()[0]
        )
        conn.executemany(
            "INSERT INTO moment_images(moment_id,image_id,position) VALUES (?, ?, ?)",
            [(moment_id, image_id, position) for position, image_id in enumerate(image_ids)],
        )
        conn.commit()

    signals_by_image = {
        image_ids[0]: {
            "technical": 0.6,
            "aesthetic": 0.8,
            "subject": 0.7,
            "model_evidence": {
                "technical": {
                    "registry_id": "nima_mobilenet_technical",
                    "checksum_verification": "human_confirmed",
                }
            },
        },
        image_ids[1]: {
            "technical": 0.8,
            "aesthetic": 0.9,
            "subject": 0.8,
            "model_evidence": {
                "technical": {
                    "registry_id": "nima_mobilenet_technical",
                    "checksum_verification": "human_confirmed",
                }
            },
        },
    }
    Ranker(str(db_path)).score(image_ids, signals_by_image=signals_by_image)

    score_result = ScoreStageHandler(str(db_path)).run(project_id=manifest.id)
    curate_result = CurateStageHandler(str(db_path)).run(project_id=manifest.id)

    recommendations = {
        image["id"]: image["recommendation_role"]
        for cluster in get_v2_clusters(db_path, manifest.id)
        for image in cluster
    }
    assert score_result["status"] == "ok"
    assert curate_result["moments_with_primary"] == 1
    assert recommendations == {
        image_ids[0]: "alternative",
        image_ids[1]: "primary",
    }


def test_stage_runner_uses_fake_handler() -> None:
    queue = JobQueue("/tmp/unused.db")
    queue.create_job = lambda **kwargs: type("Job", (), {"id": "job-1"})()  # type: ignore[assignment]
    queue.mark_running = lambda *_args, **_kwargs: None
    queue.mark_done = lambda *_args, **_kwargs: None
    runner = StageRunner(queue, DummyEmbedHandler())
    result = runner.run(project_id="p", job_type="embed")
    assert result["stage"] == "embed"


def test_legacy_score_terms_sum_to_score() -> None:
    image = {
        "face_agg": 0.8,
        "sharpness_vs_best": 0.9,
        "aesthetic": 0.6,
        "faces_present": 0.9,
        "closed_eyes": 0.2,
        "cut_off": 0.1,
        "blur_penalty": 0.1,
    }
    details = explain_score(image)
    score = stage_score(image)
    assert abs(details["score"] - score) < 1e-6
    assert abs(details["score"] - (0.50 * 0.8 + 0.25 * 0.9 + 0.10 * 0.9 + 0.10 * 0.6 - 0.08 * 0.2 - 0.08 * 0.1 - 0.05 * 0.1)) < 1e-6


def test_score_stage_leaves_unmeasured_signals_unavailable(tmp_path: Path) -> None:
    root = tmp_path / "library"
    root.mkdir()
    Image.new("RGB", (40, 30), (100, 140, 180)).save(root / "sample.jpg")
    manifest = create_project_manifest(root)
    db_path = manifest.cache_path / "picpick.db"
    LibraryScanner(db_path).scan(root, manifest.id)
    progress: list[tuple[int, int]] = []

    result = ScoreStageHandler(str(db_path)).run(
        project_id=manifest.id,
        progress_callback=lambda current, total: progress.append((current, total)) or True,
    )

    assert result["status"] == "partial"
    assert result["scores"]
    assert result["summary"]["total"] == 1
    assert result["summary"]["unavailable"] == 1
    assert result["unavailable"][0]["missing_components"] == [
        "technical",
        "aesthetic",
        "subject",
    ]
    assert all(score["score"] is None for score in result["scores"])
    assert progress == [(0, 1), (1, 1)]


def test_embed_stage_persists_model_vectors_in_batches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "library"
    root.mkdir()
    for index in range(2):
        Image.new("RGB", (40, 30), (100 + index * 30, 140, 180)).save(root / f"sample-{index}.jpg")
    manifest = create_project_manifest(root)
    db_path = manifest.cache_path / "picpick.db"
    LibraryScanner(db_path).scan(root, manifest.id)

    class FakeEmbeddingModel:
        model_id = "openclip_vit_l_14"
        checkpoint_path = Path("cached-test-model.safetensors")
        instances = 0
        batches: list[int] = []

        def __init__(self, *, project_cache_path: str | Path | None = None) -> None:
            FakeEmbeddingModel.instances += 1

        def ensure_loaded(self) -> None:
            return None

        def embed_many(self, paths: list[Path]) -> list[list[float]]:
            FakeEmbeddingModel.batches.append(len(paths))
            return [[1.0, 0.0, 0.0] for _ in paths]

    monkeypatch.setattr("picpick.workers.stages.OpenCLIPEmbeddingModel", FakeEmbeddingModel)
    progress: list[tuple[int, int]] = []
    result = EmbedStageHandler(str(db_path), batch_size=2).run(
        project_id=manifest.id,
        progress_callback=lambda current, total: progress.append((current, total)) or True,
    )

    repository = IntelligenceRepository(db_path)
    embeddings = repository.list_embedding_vectors(manifest.id)
    with sqlite3.connect(db_path) as conn:
        model = conn.execute(
            "SELECT checksum_sha256, license_id, commercial_use_status, install_state FROM model_registry WHERE id=?",
            ("openclip_vit_l_14",),
        ).fetchone()
    assert result["mode"] == "openclip"
    assert result["embedded"] == 2
    assert [row["dimension"] for row in embeddings] == [3, 3]
    assert FakeEmbeddingModel.instances == 1
    assert FakeEmbeddingModel.batches == [2]
    assert model == (None, None, "unverified", "cached_unverified")
    assert progress == [(0, 2), (2, 2)]


def test_persistent_stage_worker_recovers_after_transient_exception(tmp_path: Path) -> None:
    manifest = create_project_manifest(tmp_path / "library")
    db_path = manifest.cache_path / "picpick.db"
    queue = JobQueue(db_path)
    queue.create_job(project_id=manifest.id, job_type="score", input_fingerprint="worker-recover-test")

    worker = PersistentStageWorker(db_path, manifest.id, poll_seconds=0.01)
    original_run_job = worker._run_job
    calls = {"count": 0}

    def flaky(job_id: str, job_type: str, metadata: dict[str, object]) -> None:
        calls["count"] += 1
        if calls["count"] == 1:
            raise RuntimeError("transient worker failure")
        worker._stop.set()
        return None

    worker._run_job = flaky  # type: ignore[assignment]
    try:
        worker._run()
    finally:
        shutdown_writer(db_path)
    assert calls["count"] >= 1


def test_persistent_worker_passes_saved_settings_to_face_stage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = create_project_manifest(
        tmp_path / "library",
        settings={
            "face_detection_enabled": True,
            "face_quality_enabled": True,
            "face_identity_enabled": True,
        },
    )
    db_path = manifest.cache_path / "picpick.db"
    queue = JobQueue(db_path)
    job = queue.create_job(project_id=manifest.id, job_type="faces")
    received: dict[str, object] = {}

    class FaceStage:
        def __init__(self, _db_path: str) -> None:
            pass

        def run(self, *, project_id: str, **kwargs: object) -> dict[str, object]:
            received["project_id"] = project_id
            received["project_settings"] = kwargs.get("project_settings")
            return {
                "status": "ok",
                "summary": {"total": 0, "skipped": 0, "failed": 0},
            }

    monkeypatch.setattr("picpick.workers.processor.FaceStageHandler", FaceStage)
    worker = PersistentStageWorker(db_path, manifest.id)
    try:
        worker._run_job(job.id, "faces", {})
        assert received["project_id"] == manifest.id
        assert received["project_settings"] == {
            "face_detection_enabled": True,
            "face_quality_enabled": True,
            "face_identity_enabled": True,
            "proxy_profile": "balanced",
        }
        completed = queue.get(job.id)
        assert completed is not None
        assert completed.status == "succeeded"
        assert completed.skipped_count == 0
    finally:
        shutdown_writer(db_path)


def test_persistent_stage_worker_consumes_queued_job(tmp_path: Path) -> None:
    manifest = create_project_manifest(tmp_path / "library")
    db_path = manifest.cache_path / "picpick.db"
    queue = JobQueue(db_path)
    job = queue.create_job(project_id=manifest.id, job_type="score", input_fingerprint="worker-test")
    worker = PersistentStageWorker(db_path, manifest.id, poll_seconds=0.01)
    try:
        worker.start()
        deadline = time.monotonic() + 3.0
        current = queue.get(job.id)
        while current is not None and current.status not in {"succeeded", "failed"} and time.monotonic() < deadline:
            time.sleep(0.01)
            current = queue.get(job.id)
    finally:
        worker.stop()
        shutdown_writer(db_path)
    assert current is not None
    assert current.status == "succeeded"
    assert current.progress_current == current.progress_total == 0


def test_persistent_stage_worker_marks_reported_stage_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = create_project_manifest(tmp_path / "library")
    db_path = manifest.cache_path / "picpick.db"
    queue = JobQueue(db_path)
    job = queue.create_job(project_id=manifest.id, job_type="quality")

    class FailedQualityHandler:
        def __init__(self, _db_path: str) -> None:
            pass

        def run(self, **_kwargs: object) -> dict[str, object]:
            return {
                "status": "failed",
                "error": "Aesthetic checkpoint is not installed",
                "summary": {"total": 0, "skipped": 1, "failed": 0},
            }

    monkeypatch.setattr(
        "picpick.workers.processor.AestheticStageHandler",
        FailedQualityHandler,
    )
    worker = PersistentStageWorker(db_path, manifest.id)
    worker._run_job(job.id, "quality", {})

    result = queue.get(job.id)
    assert result is not None
    assert result.status == "failed"
    assert result.error_text == "Aesthetic checkpoint is not installed"
