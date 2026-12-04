from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path
from typing import Iterator

import pytest
from fastapi.testclient import TestClient

from picpick.api.app import create_app
from picpick.core.projects.catalog import ProjectCatalogService
from picpick.core.ranking.legacy import stage_score
from picpick.database.migrations.runner import run_migrations
from picpick.database.project_manifest import create_project_manifest
from picpick.database.repositories.folders import FolderProfileRepository
from picpick.database.repositories.intelligence import IntelligenceRepository
from picpick.scoring import CURRENT_SCORING_REVISION
from picpick.workers.processor import PersistentStageWorker
from picpick.workers.queue import JobQueue
from picpick.workers.stages import ScoreStageHandler


@pytest.fixture
def compat_client(tmp_path: Path) -> Iterator[tuple[TestClient, Path, Path, str]]:
    root = tmp_path / "library"
    cache = root / "_picpick"
    db_path = cache / "picpick.db"
    output = cache / "selected"
    source_a = root / "album" / "same.jpg"
    source_b = root / "album" / "same-2.jpg"
    source_a.parent.mkdir(parents=True)
    source_a.write_bytes(b"first-original-bytes")
    source_b.write_bytes(b"second-original-bytes")
    run_migrations(db_path)
    project_id = "test-project"
    now = "2026-11-15T12:00:00Z"

    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "INSERT INTO projects(id, name, root_path, cache_path, created_at, updated_at, settings_json, schema_version, status) VALUES (?, ?, ?, ?, ?, ?, '{}', 1, 'active')",
            (project_id, "Test project", str(root), str(cache), now, now),
        )
        image_ids: list[int] = []
        for path, relative_path in ((source_a, "album/same.jpg"), (source_b, "album/same.jpg")):
            cursor = conn.execute(
                """
                INSERT INTO images(
                    project_id, canonical_path, relative_path, file_name, folder_rel, extension,
                    file_size, mtime_ns, source_kind, proxy_strategy, first_seen_at, last_seen_at, file_state
                ) VALUES (?, ?, ?, ?, 'album', '.jpg', ?, ?, 'original', 'generate_proxy', ?, ?, 'present')
                """,
                (project_id, str(path.resolve()), relative_path, path.name, path.stat().st_size, path.stat().st_mtime_ns, now, now),
            )
            image_ids.append(int(cursor.lastrowid))

        moment_cursor = conn.execute(
            "INSERT INTO moments(project_id, title, start_at, end_at, grouping_method, confidence, user_locked, created_at) VALUES (?, 'Moment 1', 1, 2, 'legacy_12s_clip', 1, 0, ?)",
            (project_id, now),
        )
        moment_id = int(moment_cursor.lastrowid)
        for position, image_id in enumerate(image_ids):
            conn.execute(
                "INSERT INTO moment_images(moment_id, image_id, position, membership_source) VALUES (?, ?, ?, 'model')",
                (moment_id, image_id, position),
            )
            conn.execute(
                "INSERT INTO image_scores(image_id, profile_id, score_type, score, scope_type, scope_id, rank_in_scope, flags_json, created_at) VALUES (?, 'legacy', 'overall', ?, 'moment', ?, ?, ?, ?)",
                (image_id, 0.9 - position * 0.1, moment_id, position, json.dumps(["legacy-flag"] if position == 0 else []), now),
            )
            conn.execute(
                "INSERT INTO recommendations(image_id, profile_id, recommended, reason_json, created_at) VALUES (?, 'general', 1, '{\"reason\":\"test recommendation\"}', ?)",
                (image_id, now),
            )
        conn.execute(
            "INSERT INTO faces(image_id, bbox_json, face_size_px, quality_json, created_at) VALUES (?, '[0.1, 0.2, 0.5, 0.6]', 48, ?, ?)",
            (image_ids[0], json.dumps({"pitch": 1.0, "yaw": 2.0, "sharp": 3.0, "blink": 0.1, "smile": 0.2, "jaw": 0.3, "gaze": 0.4}), now),
        )
        conn.execute(
            "INSERT INTO jobs(id, project_id, job_type, status, created_at, updated_at, idempotency_key) VALUES ('job-test', ?, 'scan', 'succeeded', ?, ?, 'key')",
            (project_id, now, now),
        )
        conn.commit()

    app = create_app(
        db_path,
        project_id=project_id,
        cache_path=cache,
        output_dir=output,
        start_job_worker=False,
        project_catalog_path=tmp_path / "studio-projects.json",
    )
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        yield client, db_path, output, project_id


def test_v1_response_shapes_and_index_copy(compat_client) -> None:
    client, _db_path, _output, _project_id = compat_client
    index = client.get("/")
    assert index.status_code == 200
    assert index.content == (Path(__file__).parents[1] / "picpick" / "web_review" / "index.html").read_bytes()
    assert b"ArrowLeft" in index.content
    assert b"/api/clusters" in index.content
    assert client.get("/classic").content == index.content
    assert b"Find the photographs that matter" in client.get("/api/v2/studio").content

    clusters = client.get("/api/clusters").json()
    assert len(clusters) == 1
    assert [set(image) for image in clusters[0]] == [{"id", "s", "r", "a", "u", "f"}] * 2
    assert clusters[0][0]["u"] is None
    assert clusters[0][0]["a"] == 1
    assert clusters[0][0]["f"] == ["legacy-flag"]

    faces = client.get(f"/api/faces/{clusters[0][0]['id']}").json()
    assert set(faces[0]) == {"b", "px", "pitch", "yaw", "sharp", "blink", "smile", "jaw", "gaze"}


def test_pick_clear_round_trip_and_scoring_rerun_preserves_decision(compat_client) -> None:
    client, db_path, _output, project_id = compat_client
    image_id = client.get("/api/clusters").json()[0][0]["id"]
    assert client.post("/api/pick", json={"id": image_id, "v": 1}).json() == {"ok": True}
    assert client.get("/api/clusters").json()[0][0]["u"] == 1

    stage_score({"face_agg": 0.7, "sharpness_vs_best": 0.8, "aesthetic": None})
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE recommendations SET recommended=0 WHERE image_id=?",
            (image_id,),
        )
        conn.commit()
    assert client.get("/api/clusters").json()[0][0]["u"] == 1

    assert client.post("/api/pick", json={"id": image_id, "v": 0}).status_code == 200
    assert client.get("/api/clusters").json()[0][0]["u"] == 0
    assert client.post("/api/pick", json={"id": image_id, "v": None}).status_code == 200
    assert client.get("/api/clusters").json()[0][0]["u"] is None

    with sqlite3.connect(db_path) as conn:
        feedback_count = conn.execute("SELECT COUNT(*) FROM user_feedback WHERE image_id=?", (image_id,)).fetchone()[0]
        decision_count = conn.execute("SELECT COUNT(*) FROM current_decisions WHERE image_id=?", (image_id,)).fetchone()[0]
    assert feedback_count == 3
    assert decision_count == 0


def test_score_stage_reuses_saved_components_without_erasing_decisions(compat_client) -> None:
    client, db_path, _output, project_id = compat_client
    image_id = client.get("/api/clusters").json()[0][0]["id"]
    assert client.post("/api/pick", json={"id": image_id, "v": 1}).status_code == 200
    IntelligenceRepository(str(db_path)).save_scores(
        [
            {
                "image_id": image_id,
                "profile_id": "general",
                "score_type": "aesthetic",
                "score": 0.73,
                "confidence": 1.0,
                "components_json": json.dumps({"aesthetic": 0.73}),
                "flags_json": "[]",
                "explanation_json": json.dumps(
                    {
                        "scoring_revision": CURRENT_SCORING_REVISION,
                        "model_evidence": {
                            "aesthetic": {"model_id": "test-aesthetic"}
                        },
                    }
                ),
            }
        ]
    )

    result = ScoreStageHandler(str(db_path)).run(
        project_id=project_id,
        image_ids=[image_id],
        profile_id="general",
    )

    assert result["status"] == "partial"
    with sqlite3.connect(db_path) as conn:
        rows = dict(
            conn.execute(
                "SELECT score_type, score FROM image_scores WHERE image_id=? AND profile_id='general'",
                (image_id,),
            ).fetchall()
        )
        decision = conn.execute(
            "SELECT decision FROM current_decisions WHERE image_id=?",
            (image_id,),
        ).fetchone()
    assert rows["aesthetic"] == pytest.approx(0.73)
    assert rows["overall"] is None
    assert result["unavailable"][0]["missing_components"] == ["technical", "subject"]
    assert decision == ("pick",)
    assert client.get("/api/clusters").json()[0][0]["u"] == 1
    v2_image = client.get(f"/api/v2/projects/{project_id}/clusters").json()[0][0]
    assert v2_image["s"] is None
    assert v2_image["component_scores"]["aesthetic"] == pytest.approx(0.73)
    assert v2_image["missing_score_components"] == ["technical", "subject"]


def test_v2_primary_alternative_labels_are_audited_and_independent(compat_client) -> None:
    client, db_path, _output, project_id = compat_client
    legacy_clusters = client.get("/api/clusters").json()
    image_a, image_b = [image["id"] for image in legacy_clusters[0]]
    v2_clusters = client.get(f"/api/v2/projects/{project_id}/clusters").json()
    moment_id = v2_clusters[0][0]["moment_id"]
    assert v2_clusters[0][0]["review_label"] is None

    response = client.put(
        f"/api/v2/projects/{project_id}/images/{image_a}/review-label",
        json={"moment_id": moment_id, "label": "primary"},
    )
    assert response.status_code == 200
    assert response.json()["labels"] == [{"image_id": image_a, "label": "primary"}]

    response = client.put(
        f"/api/v2/projects/{project_id}/images/{image_b}/review-label",
        json={"moment_id": moment_id, "label": "primary"},
    )
    assert response.status_code == 200
    assert response.json()["labels"] == [
        {"image_id": image_a, "label": "alternative"},
        {"image_id": image_b, "label": "primary"},
    ]

    with sqlite3.connect(db_path) as conn:
        labels = conn.execute(
            "SELECT image_id, label FROM moment_review_labels WHERE moment_id=? ORDER BY image_id",
            (moment_id,),
        ).fetchall()
        feedback = conn.execute(
            "SELECT image_id, feedback_type, value_json FROM user_feedback WHERE feedback_type='moment_review_label' ORDER BY id"
        ).fetchall()
        decision_count = conn.execute("SELECT COUNT(*) FROM current_decisions").fetchone()[0]
        locked = conn.execute("SELECT user_locked FROM moments WHERE id=?", (moment_id,)).fetchone()[0]
    assert labels == [(image_a, "alternative"), (image_b, "primary")]
    assert len(feedback) == 3
    assert feedback[1][0] == image_a
    assert json.loads(feedback[1][2])["reason"] == "primary_replaced"
    assert decision_count == 0
    assert locked == 1

    IntelligenceRepository(str(db_path)).replace_moments(
        project_id,
        [{"image_ids": [image_a, image_b], "grouping_method": "test_regroup"}],
    )
    score_result = ScoreStageHandler(str(db_path)).run(
        project_id=project_id,
        image_ids=[image_a, image_b],
        profile_id="general",
        signals_by_image={
            image_a: {
                "technical": 0.8,
                "aesthetic": 0.7,
                "subject_visibility": 0.6,
                "model_evidence": {
                    "technical": {
                        "registry_id": "test-technical-model",
                        "checksum_verification": "human_confirmed",
                    }
                },
            },
            image_b: {
                "technical": 0.9,
                "aesthetic": 0.6,
                "subject_visibility": 0.7,
                "model_evidence": {
                    "technical": {
                        "registry_id": "test-technical-model",
                        "checksum_verification": "human_confirmed",
                    }
                },
            },
        },
    )
    assert score_result["status"] == "ok"
    persisted = client.get(f"/api/v2/projects/{project_id}/clusters").json()
    assert {image["id"]: image["review_label"] for image in persisted[0]} == {
        image_a: "alternative",
        image_b: "primary",
    }

    alternative = client.put(
        f"/api/v2/projects/{project_id}/images/{image_b}/review-label",
        json={"moment_id": moment_id, "label": "alternative"},
    )
    assert alternative.status_code == 200
    assert {item["label"] for item in alternative.json()["labels"]} == {"alternative"}
    restored_primary = client.put(
        f"/api/v2/projects/{project_id}/images/{image_b}/review-label",
        json={"moment_id": moment_id, "label": "primary"},
    )
    assert restored_primary.status_code == 200
    assert {item["image_id"]: item["label"] for item in restored_primary.json()["labels"]} == {
        image_a: "alternative",
        image_b: "primary",
    }

    cleared = client.put(
        f"/api/v2/projects/{project_id}/images/{image_b}/review-label",
        json={"moment_id": moment_id, "label": None},
    )
    assert cleared.status_code == 200
    assert cleared.json()["labels"] == [{"image_id": image_a, "label": "alternative"}]
    client.put(
        f"/api/v2/projects/{project_id}/images/{image_a}/review-label",
        json={"moment_id": moment_id, "label": None},
    )
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM moment_review_labels").fetchone()[0] == 0
        assert conn.execute(
            "SELECT COUNT(*) FROM user_feedback WHERE feedback_type='moment_review_label'"
        ).fetchone()[0] == 7
        assert conn.execute("SELECT COUNT(*) FROM current_decisions").fetchone()[0] == 0
    assert [set(image) for image in client.get("/api/clusters").json()[0]] == [
        {"id", "s", "r", "a", "u", "f"},
        {"id", "s", "r", "a", "u", "f"},
    ]


def test_review_labels_reject_wrong_project_and_nonmember(compat_client) -> None:
    client, db_path, _output, project_id = compat_client
    image_id = client.get("/api/clusters").json()[0][0]["id"]
    moment_id = client.get(f"/api/v2/projects/{project_id}/clusters").json()[0][0]["moment_id"]
    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute(
            """INSERT INTO moments(project_id, title, start_at, end_at, grouping_method, confidence, user_locked, created_at)
               VALUES (?, 'Empty moment', 3, 4, 'test', 1, 0, '2026-11-15T12:00:00Z')""",
            (project_id,),
        )
        nonmember_moment_id = int(cursor.lastrowid)
        conn.commit()

    assert client.put(
        f"/api/v2/projects/other-project/images/{image_id}/review-label",
        json={"moment_id": moment_id, "label": "primary"},
    ).status_code == 404
    assert client.put(
        f"/api/v2/projects/{project_id}/images/{image_id}/review-label",
        json={"moment_id": nonmember_moment_id, "label": "primary"},
    ).status_code == 404
    assert client.put(
        f"/api/v2/projects/{project_id}/images/{image_id}/review-label",
        json={"moment_id": moment_id, "label": "unknown"},
    ).status_code == 422


def test_cross_origin_state_change_is_rejected(compat_client) -> None:
    client, _db_path, _output, _project_id = compat_client
    response = client.post(
        "/api/pick",
        json={"id": 1, "v": 1},
        headers={"Origin": "https://evil.example"},
    )
    assert response.status_code == 403
    wrong_host = client.post(
        "/api/pick",
        json={"id": 1, "v": 1},
        headers={"Host": "evil.example", "Origin": "http://127.0.0.1"},
    )
    assert wrong_host.status_code == 403
    cluster = client.get(f"/api/v2/projects/{_project_id}/clusters").json()[0]
    blocked_label = client.put(
        f"/api/v2/projects/{_project_id}/images/{cluster[0]['id']}/review-label",
        json={"moment_id": cluster[0]["moment_id"], "label": "primary"},
        headers={"Origin": "https://evil.example"},
    )
    assert blocked_label.status_code == 403
    blocked_picker = client.post(
        "/api/v2/folder-picker",
        headers={"Origin": "https://evil.example"},
    )
    assert blocked_picker.status_code == 403


def test_export_collisions_and_reports_without_overwriting(compat_client, monkeypatch: pytest.MonkeyPatch) -> None:
    client, db_path, output, _project_id = compat_client
    with sqlite3.connect(db_path) as conn:
        conn.execute("INSERT INTO current_decisions(image_id, decision, source, updated_at) VALUES (1, 'pick', 'user', '2026-11-15T12:00:00Z')")
        conn.execute("INSERT INTO current_decisions(image_id, decision, source, updated_at) VALUES (2, 'pick', 'user', '2026-11-15T12:00:00Z')")
        conn.commit()
    destination = output / "album" / "same.jpg"
    destination.parent.mkdir(parents=True)
    destination.write_bytes(b"do-not-overwrite")

    def fail_hardlink(_source, _destination) -> None:
        raise OSError("hardlinks unavailable")

    monkeypatch.setattr("picpick.core.export.service.os.link", fail_hardlink)
    response = client.post("/api/export", json={"mode": "hardlink"})
    assert response.status_code == 200
    body = response.json()
    assert body["exported"] == 2
    assert body["hardlinked"] == 0
    assert len(body["collisions"]) == 2
    assert body["skipped"] == []
    assert destination.read_bytes() == b"do-not-overwrite"
    assert len(body["report"]) == 2

    manifest_path = Path(body["report"]["manifest"])
    csv_path = Path(body["report"]["csv"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest["files"]) == 2
    assert len(manifest["hardlink_fallbacks"]) == 2
    assert {"id", "original_path", "relative_path", "file_name", "score", "decision_source", "reason"}.issubset(manifest["files"][0])
    with csv_path.open(encoding="utf-8", newline="") as csv_file:
        assert len(list(csv.DictReader(csv_file))) == 2


def test_full_serves_original_bytes_and_v2_status_routes(compat_client) -> None:
    client, _db_path, _output, project_id = compat_client
    clusters = client.get("/api/clusters").json()
    image_id = clusters[0][0]["id"]
    assert client.get(f"/img/full/{image_id}").content == b"first-original-bytes"
    assert client.get(f"/api/v2/projects/{project_id}/status").json()["project_id"] == project_id
    job = client.get("/api/v2/jobs/job-test")
    assert job.status_code == 200
    assert job.json()["status"] == "succeeded"


def test_v2_progress_sse_and_job_controls(compat_client) -> None:
    client, _db_path, _output, project_id = compat_client
    snapshot = client.get(f"/api/v2/projects/{project_id}/status").json()
    assert snapshot["totals"]["images"] == 2
    assert snapshot["capture_time"]["total"] == 2
    assert snapshot["capture_time"]["unknown"] == 2
    assert "capture_time_unknown" in snapshot["capture_time"]["warnings"]
    assert snapshot["duplicate_analysis"] is None
    assert snapshot["proxy_settings"]["selected"]["profile"] == "balanced"
    assert {preset["profile"] for preset in snapshot["proxy_settings"]["available"]} == {
        "balanced",
        "compact",
        "detail",
    }
    assert snapshot["recent_jobs"][0]["id"] == "job-test"

    with client.stream("GET", f"/api/v2/projects/{project_id}/events?once=true") as response:
        assert response.status_code == 200
        lines = iter(response.iter_lines())
        assert next(lines) == "event: progress"
        payload = json.loads(next(lines).removeprefix("data: "))
        assert payload["project_id"] == project_id

    queued = client.post(
        f"/api/v2/projects/{project_id}/jobs",
        json={"job_type": "scan", "performance_profile": "fast"},
    ).json()
    assert queued["status"] == "queued"
    assert client.post(f"/api/v2/jobs/{queued['job_id']}/pause").json()["status"] == "paused"
    assert client.post(f"/api/v2/jobs/{queued['job_id']}/resume").json()["status"] == "queued"
    assert client.post(f"/api/v2/jobs/{queued['job_id']}/cancel").json()["status"] == "cancelled"
    image_id = client.get("/api/clusters").json()[0][0]["id"]
    retry = client.post(f"/api/v2/projects/{project_id}/files/{image_id}/retry")
    assert retry.status_code == 200
    assert retry.json()["job_type"] == "preprocess"


def test_create_named_project_endpoint(compat_client, tmp_path: Path) -> None:
    client, _db_path, _output, _project_id = compat_client
    root = tmp_path / "named-project"
    root.mkdir()

    response = client.post(
        "/api/v2/projects/create",
        json={"name": "Studio Client Shoot", "path": str(root)},
    )

    assert response.status_code == 200
    snapshot = response.json()
    assert snapshot["name"] == "Studio Client Shoot"
    assert snapshot["root_path"] == str(root.resolve())
    manifest = json.loads((root / "picpick.project.json").read_text(encoding="utf-8"))
    assert manifest["name"] == "Studio Client Shoot"
    with sqlite3.connect(root / "_picpick" / "picpick.db") as conn:
        assert conn.execute("SELECT name FROM projects").fetchone()[0] == "Studio Client Shoot"
    project_id = snapshot["project_id"]
    listed = client.get("/api/v2/projects")
    assert listed.status_code == 200
    assert listed.json()[0]["id"] == project_id
    assert listed.json()[0]["name"] == "Studio Client Shoot"

    renamed = client.put(
        f"/api/v2/projects/{project_id}/name",
        json={"name": "Renamed Client Shoot"},
    )

    assert renamed.status_code == 200
    assert renamed.json()["name"] == "Renamed Client Shoot"
    manifest = json.loads((root / "picpick.project.json").read_text(encoding="utf-8"))
    assert manifest["name"] == "Renamed Client Shoot"
    with sqlite3.connect(root / "_picpick" / "picpick.db") as conn:
        assert conn.execute("SELECT name FROM projects").fetchone()[0] == "Renamed Client Shoot"


def test_native_folder_picker_endpoint(compat_client, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client, _db_path, _output, _project_id = compat_client
    selected = tmp_path / "selected photos"
    selected.mkdir()
    monkeypatch.setattr("picpick.api.v2.select_photo_directory", lambda: selected)

    response = client.post("/api/v2/folder-picker")

    assert response.status_code == 200
    assert response.json() == {"path": str(selected)}


def test_queued_job_can_be_paused_and_resumed(compat_client) -> None:
    client, _db_path, _output, project_id = compat_client
    queued = client.post(
        f"/api/v2/projects/{project_id}/jobs",
        json={"job_type": "probe", "profile_id": "general"},
    ).json()

    paused = client.post(f"/api/v2/jobs/{queued['job_id']}/pause")
    resumed = client.post(f"/api/v2/jobs/{queued['job_id']}/resume")

    assert paused.status_code == 200
    assert paused.json()["status"] == "paused"
    assert resumed.status_code == 200
    assert resumed.json()["status"] == "queued"


def test_selected_analysis_options_are_persisted_with_jobs(compat_client) -> None:
    client, _db_path, _output, project_id = compat_client

    queued = client.post(
        f"/api/v2/projects/{project_id}/jobs",
        json={
            "job_type": "faces",
            "analysis_options": ["cluster", "face"],
        },
    ).json()

    status = client.get(f"/api/v2/jobs/{queued['job_id']}").json()
    assert status["metadata"]["analysis_options"] == ["cluster", "face"]


def test_project_catalog_completion_ignores_cancelled_redundant_stage(tmp_path: Path) -> None:
    root = tmp_path / "completed-project"
    manifest = create_project_manifest(root, name="Completed shoot")
    db_path = manifest.cache_path / "picpick.db"
    now = "2026-11-15T12:00:00Z"
    with sqlite3.connect(db_path) as conn:
        for index, job_type in enumerate(("probe", "preprocess", "cluster", "score")):
            conn.execute(
                """INSERT INTO jobs(
                       id, project_id, job_type, status, created_at, updated_at, idempotency_key
                   ) VALUES (?, ?, ?, 'succeeded', ?, ?, ?)""",
                (f"completed-{index}", manifest.id, job_type, now, now, f"key-{index}"),
            )
        conn.execute(
            """INSERT INTO jobs(
                   id, project_id, job_type, status, created_at, updated_at, idempotency_key
               ) VALUES ('scan-success', ?, 'scan', 'succeeded', ?, ?, 'scan-success')""",
            (manifest.id, now, now),
        )
        conn.execute(
            """INSERT INTO jobs(
                   id, project_id, job_type, status, created_at, updated_at, idempotency_key
               ) VALUES ('scan-cancelled', ?, 'scan', 'cancelled', ?, ?, 'scan-cancelled')""",
            (manifest.id, "2026-11-15T12:01:00Z", "2026-11-15T12:01:00Z"),
        )

    project = ProjectCatalogService(tmp_path / "projects.json").register(manifest)

    assert project["status"] == "completed"


def test_cli_landing_page_keeps_classic_review_available(tmp_path: Path) -> None:
    root = tmp_path / "library"
    manifest = create_project_manifest(root, name="Landing Test")
    app = create_app(
        manifest.cache_path / "picpick.db",
        project_id=manifest.id,
        cache_path=manifest.cache_path,
        start_job_worker=False,
        landing_ui=True,
    )
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        landing = client.get("/")
        classic = client.get("/classic")

    assert landing.status_code == 200
    assert b"Find the photographs that matter" in landing.content
    assert classic.status_code == 200
    assert b"/api/clusters" in classic.content


def test_serve_without_photo_path_starts_studio_home(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    local_app_data = tmp_path / "LocalAppData"
    monkeypatch.setenv("LOCALAPPDATA", str(local_app_data))
    captured: dict[str, object] = {}
    monkeypatch.setattr(
        "uvicorn.run",
        lambda app, **_kwargs: captured.update({"app": app}),
    )

    from picpick.app import main

    assert main(["serve", "--port", "8765"]) == 0
    app = captured["app"]
    assert app.state.studio_bootstrap is True
    assert app.state.cache_path == local_app_data / "PicPick" / "Studio" / "_picpick"
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        assert client.get("/api/v2/session").json() == {
            "active": False,
            "project_id": None,
        }
        selected_root = tmp_path / "selected-library"
        selected_root.mkdir()
        created = client.post(
            "/api/v2/projects/create",
            json={"name": "Selected shoot", "path": str(selected_root)},
        )
        assert created.status_code == 200
        assert app.state.studio_bootstrap is False
        assert client.get("/api/v2/session").json()["project_id"] == created.json()["project_id"]


def test_proxy_profile_update_is_validated_and_persisted(compat_client) -> None:
    client, _db_path, _output, project_id = compat_client
    response = client.put(
        f"/api/v2/projects/{project_id}/proxy-profile",
        json={"profile": "compact"},
    )
    assert response.status_code == 200
    assert response.json()["proxy_settings"]["selected"]["jpeg_quality"] == 82
    assert "Scan, then Preprocess" in response.json()["message"]
    assert (
        client.get(f"/api/v2/projects/{project_id}/status").json()["proxy_settings"]["selected"]["profile"]
        == "compact"
    )
    assert client.put(
        f"/api/v2/projects/{project_id}/proxy-profile",
        json={"profile": "invented"},
    ).status_code == 422


def test_cluster_job_surfaces_partial_duplicate_detection_errors(compat_client) -> None:
    client, db_path, _output, project_id = compat_client
    with sqlite3.connect(db_path) as conn:
        conn.execute("UPDATE images SET perceptual_hash='invalid-hash' WHERE id=1")
        conn.commit()
    job = JobQueue(db_path).create_job(
        project_id=project_id,
        job_type="cluster",
        input_fingerprint="duplicate-status-integration",
    )

    PersistentStageWorker(db_path, project_id)._run_job(job.id, "cluster", {})

    job_status = client.get(f"/api/v2/jobs/{job.id}").json()
    assert job_status["status"] == "succeeded"
    assert job_status["failed_count"] == 1
    analysis = client.get(f"/api/v2/projects/{project_id}/status").json()["duplicate_analysis"]
    assert analysis["status"] == "partial"
    assert analysis["exact_status"] == "succeeded"
    assert analysis["near_status"] == "partial"
    assert len(analysis["near_errors"]) == 1


def test_why_folder_override_and_v2_export_modes(compat_client) -> None:
    client, db_path, output, project_id = compat_client
    image_id = client.get("/api/clusters").json()[0][0]["id"]
    why = client.get(f"/api/v2/images/{image_id}/why").json()
    assert why["score"] == pytest.approx(0.9)
    assert why["rank_in_moment"] == 0
    assert why["decision_source"] == "recommendation"
    assert why["comparison_to_best"]["image_id"] == image_id

    with sqlite3.connect(db_path) as conn:
        conn.execute("UPDATE images SET width=6000, height=4000 WHERE project_id=? AND id=?", (project_id, image_id))
        conn.execute(
            """INSERT INTO folder_profiles(
                project_id, folder_rel, sampled_count, detected_strategy, probed_at
            ) VALUES (?, 'album', 2, 'use_as_is', '2026-11-15T12:00:00Z')""",
            (project_id,),
        )
        conn.commit()
    override = client.put(
        f"/api/v2/projects/{project_id}/folders/album/override",
        json={"strategy": "use_as_is"},
    )
    assert override.status_code == 200
    with sqlite3.connect(db_path) as conn:
        folder = conn.execute("SELECT user_override FROM folder_profiles WHERE project_id=? AND folder_rel='album'", (project_id,)).fetchone()
    assert folder[0] == "use_as_is"
    with sqlite3.connect(db_path) as conn:
        strategies = conn.execute("SELECT id, proxy_strategy FROM images WHERE project_id=? ORDER BY id", (project_id,)).fetchall()
    assert strategies == [(1, "generate_proxy"), (2, "use_as_is")]
    FolderProfileRepository(db_path).upsert(
        {
            "project_id": project_id,
            "folder_rel": "album",
            "sampled_count": 2,
            "median_long_side": 1200,
            "formats_json": "[]",
            "has_exif_time_ratio": 0.0,
            "mtime_spread_seconds": 1.0,
            "detected_strategy": "use_as_is",
            "user_override": None,
            "warnings_json": "[]",
            "probed_at": "2026-11-16T00:00:00Z",
        }
    )
    with sqlite3.connect(db_path) as conn:
        folder = conn.execute("SELECT user_override FROM folder_profiles WHERE project_id=? AND folder_rel='album'", (project_id,)).fetchone()
    assert folder[0] == "use_as_is"

    manifest = client.post(f"/api/v2/projects/{project_id}/export", json={"mode": "manifest"}).json()
    assert manifest["exported"] == 2
    assert Path(manifest["report"]["manifest"]).is_file()
    filenames = client.post(f"/api/v2/projects/{project_id}/export", json={"mode": "filename_list"}).json()
    assert Path(filenames["report"]["filenames"]).read_text(encoding="utf-8").splitlines() == ["same.jpg", "same-2.jpg"]
    assert list(output.glob("picpick-export-*.json"))


def test_export_original_filename_csv_and_original_files(compat_client) -> None:
    client, db_path, output, project_id = compat_client
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE images SET relative_path='album/same-2.jpg' WHERE id=2"
        )
        conn.commit()

    csv_result = client.post(
        f"/api/v2/projects/{project_id}/export",
        json={"mode": "filename_list", "filename_format": "csv"},
    ).json()
    csv_path = Path(csv_result["report"]["filenames"])
    with csv_path.open(encoding="utf-8", newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))
    assert {row["file_name"] for row in rows} == {"same.jpg", "same-2.jpg"}
    assert {
        row["file_name"]: row["relative_path"] for row in rows
    } == {
        "same.jpg": "album/same.jpg",
        "same-2.jpg": "album/same-2.jpg",
    }
    assert all(Path(row["original_path"]).is_file() for row in rows)
    assert {
        row["file_name"]: Path(row["original_path"]).name for row in rows
    } == {"same.jpg": "same.jpg", "same-2.jpg": "same-2.jpg"}

    copied = client.post(
        f"/api/v2/projects/{project_id}/export",
        json={"mode": "copy"},
    ).json()
    assert copied["exported"] == 2
    assert (output / "album" / "same.jpg").read_bytes() == b"first-original-bytes"
    assert (output / "album" / "same-2.jpg").read_bytes() == b"second-original-bytes"


def test_why_exposes_all_score_rows_and_moment_comparison(compat_client) -> None:
    client, db_path, _output, project_id = compat_client
    image_ids = [image["id"] for image in client.get("/api/clusters").json()[0]]
    result = ScoreStageHandler(str(db_path)).run(
        project_id=project_id,
        image_ids=image_ids,
        profile_id="general",
        signals_by_image={
            image_ids[0]: {
                "technical": 0.9,
                "aesthetic": 0.9,
                "subject_visibility": 0.8,
                "model_evidence": {
                    "technical": {
                        "registry_id": "test-technical-model",
                        "checksum_verification": "human_confirmed",
                    }
                },
            },
            image_ids[1]: {
                "technical": 0.2,
                "aesthetic": 0.2,
                "subject_visibility": 0.2,
                "model_evidence": {
                    "technical": {
                        "registry_id": "test-technical-model",
                        "checksum_verification": "human_confirmed",
                    }
                },
            },
        },
    )
    assert result["status"] == "ok"

    why = client.get(f"/api/v2/images/{image_ids[0]}/why?profile_id=general").json()
    assert {score["score_type"] for score in why["scores"]} == {
        "technical",
        "aesthetic",
        "subject",
        "overall",
    }
    comparison = why["moment_comparison"]
    assert len(comparison) == 2
    assert comparison[0]["image_id"] == image_ids[0]
    assert comparison[0]["rank"] == 1
    assert comparison[0]["ranking_reason"].startswith("Highest available overall score")
    assert set(comparison[0]["scores"]) == {"technical", "aesthetic", "subject", "overall"}
    assert comparison[1]["rank"] == 2
    assert comparison[1]["score_delta_to_best"] > 0


def test_why_hides_historical_heuristic_scores_from_ranks_and_recommendations(compat_client) -> None:
    client, db_path, _output, project_id = compat_client
    image_id = client.get("/api/clusters").json()[0][0]["id"]
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """INSERT INTO image_scores(
                   image_id, profile_id, score_type, score, scope_type, scope_id,
                   explanation_json, created_at
               ) VALUES (?, 'general', 'overall', 0.99, 'image', ?, '{}', '2026-11-30T00:00:00Z')""",
            (image_id, image_id),
        )
        conn.commit()

    why = client.get(f"/api/v2/images/{image_id}/why?profile_id=general").json()

    assert why["score"] is None
    assert why["rank_in_moment"] is None
    assert why["explanation"]["stale"] is True
    assert why["recommended"] is None
    stale_overall = next(score for score in why["scores"] if score["score_type"] == "overall")
    assert stale_overall["score"] is None
    assert stale_overall["explanation"]["stale"] is True
    current_comparison = next(
        item for item in why["moment_comparison"] if item["image_id"] == image_id
    )
    assert current_comparison["rank"] is None


def test_open_project_switches_active_session(compat_client, tmp_path: Path) -> None:
    client, _db_path, _output, _project_id = compat_client
    project_root = tmp_path / "second-library"
    manifest = create_project_manifest(project_root, name="Existing project")
    response = client.post("/api/v2/projects/open", json={"path": str(project_root)})
    assert response.status_code == 200
    opened = response.json()
    assert opened["root_path"] == str(project_root.resolve())
    assert opened["project_id"] == manifest.id
    assert opened["name"] == "Existing project"
    assert client.get("/api/v2/session").json()["project_id"] == opened["project_id"]
