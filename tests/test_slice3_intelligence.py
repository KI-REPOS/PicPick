from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from picpick.core.curation.mmr import AlbumCurator
from picpick.evaluation.harness import (
    EvaluationHarness,
    album_redundancy,
    pairwise_clustering_f1,
    pairwise_ranking_accuracy,
    primary_pick_accuracy,
)
from picpick.core.organization.organizer import Organizer
from picpick.core.preprocessing.builder import (
    CLIP_ASPECT_VERSION,
    CLIP_V1_SQUASH_VERSION,
    preprocess_clip_image,
)
from picpick.core.ranking.legacy import stage_score
from picpick.core.ranking.ranker import Ranker, score_components
from picpick.core.similarity.index import EmbeddingIndex, decode_embedding
from picpick.core.similarity.service import SimilarityService
from picpick.database.repositories.review import ReviewRepository
from picpick.database.repositories.intelligence import IntelligenceRepository
from picpick.database.project_manifest import create_project_manifest
from picpick.workers.stages import ClusterStageHandler


def _project_db(root: Path) -> tuple[str, Path]:
    project = create_project_manifest(root / "library")
    return project.id, project.cache_path / "picpick.db"


def _insert_image(
    conn: sqlite3.Connection,
    project_id: str,
    image_path: Path,
    *,
    captured_at: float | None = None,
    perceptual_hash: str | None = None,
) -> int:
    stat = image_path.stat()
    cursor = conn.execute(
        """INSERT INTO images(
            project_id, canonical_path, relative_path, file_name, extension, file_size, mtime_ns,
            perceptual_hash, captured_at, source_kind, first_seen_at, last_seen_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'original', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')""",
        (
            project_id,
            str(image_path.resolve()),
            image_path.name,
            image_path.name,
            image_path.suffix.lower().lstrip("."),
            stat.st_size,
            stat.st_mtime_ns,
            perceptual_hash,
            captured_at,
        ),
    )
    return int(cursor.lastrowid)


def test_clip_preprocessing_keeps_v1_and_preserves_aspect_ratio() -> None:
    source = Image.new("RGB", (400, 200), (240, 20, 10))
    aspect = preprocess_clip_image(source)
    squash = preprocess_clip_image(source, preprocessing_version=CLIP_V1_SQUASH_VERSION)

    assert CLIP_ASPECT_VERSION != CLIP_V1_SQUASH_VERSION
    assert aspect.size == squash.size == (224, 224)
    assert aspect.getpixel((112, 0)) == (127, 127, 127)
    assert aspect.getpixel((112, 112)) == (240, 20, 10)
    assert squash.getpixel((112, 0)) == (240, 20, 10)
    with pytest.raises(ValueError):
        preprocess_clip_image(source, preprocessing_version="unknown")


def test_exact_and_near_duplicates_use_separate_relations(tmp_path: Path) -> None:
    project_id, db_path = _project_db(tmp_path)
    source = tmp_path / "one.jpg"
    Image.new("RGB", (32, 24), (10, 20, 30)).save(source)
    duplicate = tmp_path / "copy.jpg"
    duplicate.write_bytes(source.read_bytes())
    near_left = tmp_path / "near-left.jpg"
    near_right = tmp_path / "near-right.jpg"
    Image.new("RGB", (32, 24), (40, 50, 60)).save(near_left)
    Image.new("RGB", (32, 24), (60, 50, 40)).save(near_right)
    partial_left = tmp_path / "partial-left.bin"
    partial_right = tmp_path / "partial-right.bin"
    partial_prefix = b"a" * 65536
    partial_suffix = b"z" * 65536
    partial_left.write_bytes(partial_prefix + b"b" * 1000 + partial_suffix)
    partial_right.write_bytes(partial_prefix + b"c" * 1000 + partial_suffix)
    with sqlite3.connect(db_path) as conn:
        first = _insert_image(conn, project_id, source)
        second = _insert_image(conn, project_id, duplicate)
        third = _insert_image(conn, project_id, near_left, perceptual_hash="0000")
        fourth = _insert_image(conn, project_id, near_right, perceptual_hash="0001")
        _insert_image(conn, project_id, partial_left)
        _insert_image(conn, project_id, partial_right)
        conn.commit()

    service = SimilarityService(db_path)
    assert service.find_exact_duplicates(project_id) == [[first, second]]
    assert service.find_near_duplicates(project_id, phash_max_distance=1) == [[third, fourth]]
    with sqlite3.connect(db_path) as conn:
        relations = conn.execute("SELECT relation_type, COUNT(*) FROM image_groups GROUP BY relation_type").fetchall()
    assert dict(relations) == {"exact_duplicate": 1, "near_duplicate": 1}


def test_cluster_stage_persists_clean_zero_duplicate_result(tmp_path: Path) -> None:
    project_id, db_path = _project_db(tmp_path)
    assert ReviewRepository(db_path).project_snapshot(project_id)["totals"]["exact_duplicates"] == 0
    assert ReviewRepository(db_path).project_snapshot(project_id)["totals"]["near_duplicates"] == 0
    assert ReviewRepository(db_path).project_snapshot(project_id)["duplicate_analysis"] is None

    result = ClusterStageHandler(str(db_path)).run(project_id=project_id)

    assert result["exact_duplicate_groups"] == 0
    assert result["near_duplicate_groups"] == 0
    assert result["summary"] == {"total": 0, "skipped": 0, "failed": 0}
    analysis = ReviewRepository(db_path).project_snapshot(project_id)["duplicate_analysis"]
    assert analysis["status"] == "succeeded"
    assert analysis["image_count"] == 0
    assert analysis["exact_status"] == analysis["near_status"] == "succeeded"
    assert analysis["exact_group_count"] == analysis["near_group_count"] == 0
    assert analysis["exact_errors"] == analysis["near_errors"] == []


def test_cluster_stage_reports_persisted_duplicate_groups(tmp_path: Path) -> None:
    project_id, db_path = _project_db(tmp_path)
    exact_left = tmp_path / "exact-left.jpg"
    Image.new("RGB", (32, 24), (10, 20, 30)).save(exact_left)
    exact_right = tmp_path / "exact-right.jpg"
    exact_right.write_bytes(exact_left.read_bytes())
    near_left = tmp_path / "near-left.jpg"
    near_right = tmp_path / "near-right.jpg"
    Image.new("RGB", (32, 24), (40, 50, 60)).save(near_left)
    Image.new("RGB", (32, 24), (60, 50, 40)).save(near_right)
    with sqlite3.connect(db_path) as conn:
        exact_ids = [_insert_image(conn, project_id, path) for path in (exact_left, exact_right)]
        near_ids = [
            _insert_image(conn, project_id, near_left, perceptual_hash="0000"),
            _insert_image(conn, project_id, near_right, perceptual_hash="0001"),
        ]
        conn.commit()

    result = ClusterStageHandler(str(db_path)).run(project_id=project_id)

    assert result["exact_duplicate_groups"] == 1
    assert result["near_duplicate_groups"] == 1
    assert result["duplicate_errors"] == {"exact": [], "near": []}
    analysis = ReviewRepository(db_path).project_snapshot(project_id)["duplicate_analysis"]
    assert analysis["status"] == "succeeded"
    assert analysis["image_count"] == 4
    assert analysis["exact_group_count"] == analysis["near_group_count"] == 1
    with sqlite3.connect(db_path) as conn:
        relations = conn.execute(
            """SELECT g.relation_type, m.image_id
               FROM image_groups g JOIN image_group_members m ON m.group_id=g.id
               WHERE g.project_id=? ORDER BY g.relation_type, m.image_id""",
            (project_id,),
        ).fetchall()
    assert {kind: sorted(image_id for relation, image_id in relations if relation == kind)
            for kind in ("exact_duplicate", "near_duplicate")} == {
        "exact_duplicate": sorted(exact_ids),
        "near_duplicate": sorted(near_ids),
    }


def test_cluster_stage_keeps_exact_and_near_errors_separate(tmp_path: Path) -> None:
    project_id, db_path = _project_db(tmp_path)
    missing = tmp_path / "missing.jpg"
    peer = tmp_path / "peer.jpg"
    Image.new("RGB", (24, 24), (100, 20, 10)).save(missing)
    peer.write_bytes(missing.read_bytes())
    with sqlite3.connect(db_path) as conn:
        missing_id = _insert_image(conn, project_id, missing, perceptual_hash="not-a-hash")
        _insert_image(conn, project_id, peer)
        conn.commit()
    missing.unlink()

    result = ClusterStageHandler(str(db_path)).run(project_id=project_id)

    exact_errors = result["duplicate_errors"]["exact"]
    near_errors = result["duplicate_errors"]["near"]
    assert any(f"image {missing_id}" in error and "partially hashed" in error for error in exact_errors)
    assert any(f"image {missing_id}" in error and "invalid perceptual hash" in error for error in near_errors)
    assert result["summary"]["failed"] == len(exact_errors) + len(near_errors)
    analysis = ReviewRepository(db_path).project_snapshot(project_id)["duplicate_analysis"]
    assert analysis["status"] == "partial"
    assert analysis["exact_status"] == analysis["near_status"] == "partial"
    assert analysis["exact_errors"] == exact_errors
    assert analysis["near_errors"] == near_errors


def test_cluster_stage_persists_fatal_duplicate_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_id, db_path = _project_db(tmp_path)

    def fail_exact(*_args, **_kwargs):
        raise OSError("hash storage unavailable")

    monkeypatch.setattr(SimilarityService, "find_exact_duplicates", fail_exact)
    with pytest.raises(OSError, match="hash storage unavailable"):
        ClusterStageHandler(str(db_path)).run(project_id=project_id)

    analysis = ReviewRepository(db_path).project_snapshot(project_id)["duplicate_analysis"]
    assert analysis["status"] == "failed"
    assert analysis["exact_status"] == "failed"
    assert analysis["near_status"] == "not_run"
    assert analysis["error_text"] == "OSError: hash storage unavailable"
    assert analysis["exact_errors"] == ["OSError: hash storage unavailable"]


def test_embedding_decode_and_numpy_index_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "faiss", None)
    vectors = [
        (1, np.asarray([1.0, 0.0], dtype=np.float32)),
        (2, np.asarray([0.9, 0.1], dtype=np.float32)),
        (3, np.asarray([0.0, 1.0], dtype=np.float32)),
    ]
    index = EmbeddingIndex(vectors)
    assert index._faiss_index is None
    hits = index.search(1, 2)
    assert [image_id for image_id, _ in hits] == [2, 3]
    row = {"dtype": "float32", "dimension": 2, "vector": np.asarray([1, 2], dtype="<f4").tobytes()}
    assert decode_embedding(row).tolist() == [1.0, 2.0]
    with pytest.raises(ValueError):
        decode_embedding({**row, "vector": b"bad"})


def test_embedding_versions_remain_distinct_and_are_not_cross_compared(tmp_path: Path) -> None:
    project_id, db_path = _project_db(tmp_path)
    paths = []
    for index in range(2):
        path = tmp_path / f"embedding-{index}.jpg"
        Image.new("RGB", (20, 20), (index * 50, 0, 0)).save(path)
        paths.append(path)
    with sqlite3.connect(db_path) as conn:
        ids = [_insert_image(conn, project_id, path) for path in paths]
        conn.execute(
            "INSERT INTO model_registry(id, display_name, version, model_kind, install_policy, created_at, updated_at) VALUES ('test-clip', 'Test CLIP', '1', 'embedding', 'optional', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')"
        )
        conn.commit()

    repository = IntelligenceRepository(db_path)
    repository.upsert_embedding(ids[0], "test-clip", "1", CLIP_ASPECT_VERSION, [1.0, 0.0])
    repository.upsert_embedding(ids[1], "test-clip", "1", CLIP_ASPECT_VERSION, [-1.0, 0.0])
    repository.upsert_embedding(ids[0], "test-clip", "1", CLIP_V1_SQUASH_VERSION, [0.0, 1.0])
    repository.upsert_embedding(ids[1], "test-clip", "1", CLIP_V1_SQUASH_VERSION, [1.0, 0.0])
    with sqlite3.connect(db_path) as conn:
        row_count = conn.execute("SELECT COUNT(*) FROM image_embeddings WHERE model_id='test-clip'").fetchone()[0]
    assert row_count == 4
    assert SimilarityService(db_path).find_near_duplicates(project_id, threshold=0.1) == []


def test_embedding_near_duplicates_use_cosine_distance(tmp_path: Path) -> None:
    project_id, db_path = _project_db(tmp_path)
    paths = []
    for index in range(2):
        path = tmp_path / f"near-embedding-{index}.jpg"
        Image.new("RGB", (20, 20), (index * 50, 0, 0)).save(path)
        paths.append(path)
    with sqlite3.connect(db_path) as conn:
        ids = [_insert_image(conn, project_id, path) for path in paths]
        conn.execute(
            "INSERT INTO model_registry(id, display_name, version, model_kind, install_policy, created_at, updated_at) VALUES ('near-clip', 'Near CLIP', '1', 'embedding', 'optional', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')"
        )
        conn.commit()
    repository = IntelligenceRepository(db_path)
    repository.upsert_embedding(ids[0], "near-clip", "1", CLIP_ASPECT_VERSION, [1.0, 0.0])
    repository.upsert_embedding(ids[1], "near-clip", "1", CLIP_ASPECT_VERSION, [0.99, 0.01])
    assert SimilarityService(db_path).find_near_duplicates(project_id, threshold=0.02) == [ids]


def test_event_and_moment_groups_are_distinct_and_locked(tmp_path: Path) -> None:
    project_id, db_path = _project_db(tmp_path)
    paths = []
    for index in range(3):
        path = tmp_path / f"event-{index}.jpg"
        Image.new("RGB", (20, 20), (index * 30, 0, 0)).save(path)
        paths.append(path)
    with sqlite3.connect(db_path) as conn:
        ids = [_insert_image(conn, project_id, path, captured_at=value) for path, value in zip(paths, (0.0, 10.0, 30.0))]
        conn.commit()

    organizer = Organizer(str(db_path))
    event_result = organizer.build_events(project_id, gap_seconds=3600)
    assert event_result["groups_created"] == 1
    event_id = next(iter(event_result["image_to_event"].values()))
    moment_result = organizer.build_moments(event_id, burst_gap_seconds=12)
    assert moment_result["groups_created"] == 2
    locked_moment_id = moment_result["moment_ids"][0]
    organizer.edit_event_membership(event_id, ids)
    organizer.edit_moment_membership(locked_moment_id, [ids[1]])

    organizer.build_events(project_id, gap_seconds=1)
    organizer.build_moments(event_id, burst_gap_seconds=1)
    with sqlite3.connect(db_path) as conn:
        event_members = conn.execute("SELECT image_id FROM event_images WHERE event_id=? ORDER BY image_id", (event_id,)).fetchall()
        locked_moment = conn.execute("SELECT user_locked FROM moments WHERE id=?", (locked_moment_id,)).fetchone()
        locked_members = conn.execute("SELECT image_id, membership_source FROM moment_images WHERE moment_id=?", (locked_moment_id,)).fetchall()
    assert [row[0] for row in event_members] == ids
    assert locked_moment[0] == 1
    assert locked_members == [(ids[1], "user")]


def test_organization_rerun_replaces_generated_moments_without_orphans(tmp_path: Path) -> None:
    project_id, db_path = _project_db(tmp_path)
    image_path = tmp_path / "rerun.jpg"
    Image.new("RGB", (20, 20), (10, 20, 30)).save(image_path)
    with sqlite3.connect(db_path) as conn:
        _insert_image(conn, project_id, image_path, captured_at=100.0)
        conn.commit()

    organizer = Organizer(str(db_path))
    for _ in range(2):
        events = organizer.build_events(project_id)
        event_id = next(iter(events["image_to_event"].values()))
        organizer.build_moments(event_id)
    with sqlite3.connect(db_path) as conn:
        event_count = conn.execute("SELECT COUNT(*) FROM events WHERE project_id=?", (project_id,)).fetchone()[0]
        moment_rows = conn.execute("SELECT event_id FROM moments WHERE project_id=?", (project_id,)).fetchall()
    assert event_count == 1
    assert moment_rows == [(event_id,)]


def test_organizer_splits_same_source_burst_by_embedding_similarity(tmp_path: Path) -> None:
    project_id, db_path = _project_db(tmp_path)
    paths = []
    for index in range(4):
        path = tmp_path / f"continuous-{index}.jpg"
        Image.new("RGB", (20, 20), (index * 20, 10, 20)).save(path)
        paths.append(path)
    with sqlite3.connect(db_path) as conn:
        ids = [_insert_image(conn, project_id, path, captured_at=float(index)) for index, path in enumerate(paths)]
        conn.execute(
            "INSERT INTO model_registry(id, display_name, version, model_kind, install_policy, created_at, updated_at) VALUES ('burst-clip', 'Burst CLIP', '1', 'embedding', 'optional', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')"
        )
        conn.commit()

    repository = IntelligenceRepository(db_path)
    vectors = [
        [1.0, 0.0],
        [0.99, 0.01],
        [0.0, 1.0],
        [0.01, 0.99],
    ]
    for image_id, vector in zip(ids, vectors):
        repository.upsert_embedding(image_id, "burst-clip", "1", CLIP_ASPECT_VERSION, vector)

    organizer = Organizer(str(db_path))
    event_result = organizer.build_events(project_id, gap_seconds=3600)
    assert event_result["groups_created"] == 1
    event_id = next(iter(event_result["image_to_event"].values()))
    moment_result = organizer.build_moments(event_id, burst_gap_seconds=12)
    assert moment_result["groups_created"] == 2
    assert moment_result["moment_ids"]


def test_unix_timestamp_distances_keep_float64_precision(tmp_path: Path) -> None:
    project_id, db_path = _project_db(tmp_path)
    paths = [tmp_path / f"unix-{index}.jpg" for index in range(6)]
    for path in paths:
        Image.new("RGB", (20, 20), (10, 20, 30)).save(path)
    timestamps = [1794544072.0, 1794544076.0, 1794544080.0, 1794544084.0, 1794544088.0, 1794544092.0]
    vectors = [[1.0, 0.0], [0.99, 0.01], [0.98, 0.02], [0.0, 1.0], [0.01, 0.99], [0.02, 0.98]]
    with sqlite3.connect(db_path) as conn:
        ids = [_insert_image(conn, project_id, path, captured_at=value) for path, value in zip(paths, timestamps)]
        conn.execute(
            "INSERT INTO model_registry(id, display_name, version, model_kind, install_policy, created_at, updated_at) VALUES ('unix-clip', 'Unix CLIP', '1', 'embedding', 'optional', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')"
        )
        conn.commit()

    repository = IntelligenceRepository(db_path)
    embedding_vectors = {}
    for image_id, vector in zip(ids, vectors):
        repository.upsert_embedding(image_id, "unix-clip", "1", CLIP_ASPECT_VERSION, vector)
        embedding_vectors[image_id] = np.asarray(vector, dtype=np.float32)

    groups = __import__("picpick.core.organization.organizer", fromlist=["group_by_time_gap"]).group_by_time_gap(
        [{"id": image_id, "captured_at": timestamp, "relative_path": path.name} for image_id, timestamp, path in zip(ids, timestamps, paths)],
        12.0,
        embedding_vectors=embedding_vectors,
    )

    assert len(groups) == 2


def test_grouping_method_discloses_mtime_fallback() -> None:
    from picpick.core.organization.organizer import group_by_time_gap

    mtime_group = group_by_time_gap(
        [
            {"id": 1, "captured_at": 100.0, "captured_at_source": "mtime"},
            {"id": 2, "captured_at": 101.0, "captured_at_source": "mtime"},
        ],
        10.0,
    )[0]
    exif_group = group_by_time_gap(
        [
            {"id": 3, "captured_at": 100.0, "captured_at_source": "exif", "captured_at_timezone_known": True},
            {"id": 4, "captured_at": 101.0, "captured_at_source": "exif", "captured_at_timezone_known": True},
        ],
        10.0,
    )[0]

    assert mtime_group["grouping_method"] == "mtime_gap"
    assert mtime_group["confidence"] is None
    assert exif_group["grouping_method"] == "capture_time_gap"
    assert exif_group["confidence"] == 1.0


def test_organizer_keeps_missing_timestamp_images_in_same_burst(tmp_path: Path) -> None:
    project_id, db_path = _project_db(tmp_path)
    paths = [tmp_path / f"burst-{index}.jpg" for index in range(3)]
    for path in paths:
        Image.new("RGB", (20, 20), (10, 20, 30)).save(path)
    with sqlite3.connect(db_path) as conn:
        ids = [_insert_image(conn, project_id, path, captured_at=None) for path in paths]
        conn.commit()

    organizer = Organizer(str(db_path))
    event_result = organizer.build_events(project_id, gap_seconds=3600)
    assert event_result["groups_created"] == 1
    event_id = next(iter(event_result["image_to_event"].values()))
    moment_result = organizer.build_moments(event_id, burst_gap_seconds=12)
    assert moment_result["groups_created"] == 1
    with sqlite3.connect(db_path) as conn:
        stored_moment_ids = conn.execute("SELECT id FROM moments WHERE event_id=? ORDER BY id", (event_id,)).fetchall()
    assert moment_result["moment_ids"] == [row[0] for row in stored_moment_ids]


def test_organizer_uses_visual_fallback_when_embeddings_are_missing(tmp_path: Path) -> None:
    project_id, db_path = _project_db(tmp_path)
    colors = [(220, 20, 20), (220, 20, 20), (20, 20, 220), (20, 20, 220)]
    paths = []
    for index, color in enumerate(colors):
        path = tmp_path / f"visual-{index}.jpg"
        Image.new("RGB", (32, 24), color).save(path)
        paths.append(path)
    with sqlite3.connect(db_path) as conn:
        ids = [_insert_image(conn, project_id, path, captured_at=float(index)) for index, path in enumerate(paths)]
        conn.commit()

    organizer = Organizer(str(db_path))
    event_result = organizer.build_events(project_id, gap_seconds=3600)
    assert event_result["groups_created"] == 1
    event_id = next(iter(event_result["image_to_event"].values()))
    moment_result = organizer.build_moments(event_id, burst_gap_seconds=12)

    assert moment_result["groups_created"] == 2
    with sqlite3.connect(db_path) as conn:
        moment_groups = conn.execute(
            "SELECT COUNT(*) FROM moment_images WHERE moment_id IN (SELECT id FROM moments WHERE event_id=?)",
            (event_id,),
        ).fetchone()[0]
    assert moment_groups == len(ids)


def test_component_scores_have_explanations_and_unavailable_is_null(tmp_path: Path) -> None:
    missing = score_components({})
    assert all(item["score"] is None for item in missing)
    assert missing[-1]["explanation"]["missing_components"] == ["technical", "aesthetic", "subject"]
    assert missing[-1]["explanation"]["provisional"] is True

    evidence = {"aesthetic": {"registry_id": "aesthetic_head", "provisional": True}}
    with_model = score_components(
        {"aesthetic": 0.8, "model_evidence": evidence, "provisional": True}
    )
    aesthetic = next(item for item in with_model if item["score_type"] == "aesthetic")
    assert aesthetic["explanation"]["model_evidence"] == evidence["aesthetic"]
    assert with_model[-1]["explanation"]["model_evidence"] == evidence
    assert with_model[-1]["score"] is None
    assert with_model[-1]["explanation"]["missing_weighted_components"] == [
        "technical",
        "subject",
    ]

    aesthetic_only = score_components(
        {"aesthetic": 0.8},
        profile_weights={"technical": 0.0, "aesthetic": 1.0, "subject": 0.0},
    )[-1]
    assert aesthetic_only["score"] == pytest.approx(0.8)
    assert aesthetic_only["explanation"]["ranking_eligible"] is True

    saved_components = score_components(
        {
            "technical": 0.8,
            "aesthetic": 0.7,
            "subject": 0.6,
            "model_evidence": {
                "technical": {
                    "registry_id": "test-technical-model",
                    "checksum_verification": "human_confirmed",
                }
            },
            "component_confidence": {
                "technical": 0.75,
                "aesthetic": 1.0,
                "subject": 0.5,
            },
        }
    )[-1]
    assert saved_components["score"] == pytest.approx(0.705)
    assert saved_components["confidence"] == pytest.approx(0.725)

    diagnostic_measurements = score_components(
        {
            "sharpness": 0.9,
            "exposure": 0.9,
            "clipping": 0.0,
            "model_evidence": {
                "technical": {
                    "registry_id": "test-technical-model",
                    "checksum_verification": "human_confirmed",
                }
            },
        }
    )
    assert next(
        item
        for item in diagnostic_measurements
        if item["score_type"] == "technical"
    )["score"] is None

    unverified_model = score_components(
        {
            "technical": 0.8,
            "model_evidence": {
                "technical": {
                    "registry_id": "test-technical-model",
                    "checksum_verification": "unverified",
                }
            },
        }
    )
    assert next(
        item for item in unverified_model if item["score_type"] == "technical"
    )["score"] is None

    signals = {"face_agg": 0.8, "sharpness_vs_best": 0.7, "aesthetic": 0.9, "faces_present": 1.0}
    legacy = score_components(signals, profile_id="legacy")[0]
    assert legacy["score"] == stage_score(signals)
    assert legacy["explanation"]["source"] == "legacy_stage_score"

    project_id, db_path = _project_db(tmp_path)
    image_path = tmp_path / "score.jpg"
    Image.new("RGB", (20, 20), (10, 20, 30)).save(image_path)
    with sqlite3.connect(db_path) as conn:
        image_id = _insert_image(conn, project_id, image_path)
        conn.commit()
    Ranker(str(db_path)).score([image_id])
    with sqlite3.connect(db_path) as conn:
        stored = conn.execute("SELECT score, explanation_json FROM image_scores WHERE image_id=? AND score_type='overall'", (image_id,)).fetchone()
    assert stored[0] is None
    assert json.loads(stored[1])["missing_components"] == [
        "technical",
        "aesthetic",
        "subject",
    ]

    unavailable_scores = Ranker(str(db_path)).score(
        [image_id],
        profile_id="model-unavailable",
        signals_by_image={image_id: {"aesthetic": None}},
    )
    unavailable_aesthetic = next(
        item for item in unavailable_scores if item["score_type"] == "aesthetic"
    )
    assert unavailable_aesthetic["score"] is None


def test_mmr_honors_locked_picks_and_moment_diversity(tmp_path: Path) -> None:
    project_id, db_path = _project_db(tmp_path)
    paths = []
    for index in range(4):
        path = tmp_path / f"album-{index}.jpg"
        Image.new("RGB", (20, 20), (index * 30, 10, 0)).save(path)
        paths.append(path)
    with sqlite3.connect(db_path) as conn:
        ids = [_insert_image(conn, project_id, path, captured_at=float(index)) for index, path in enumerate(paths)]
        moments = []
        for moment_images in (ids[:2], ids[2:]):
            cursor = conn.execute(
                "INSERT INTO moments(project_id, title, start_at, end_at, grouping_method, confidence, created_at) VALUES (?, 'test', 0, 1, 'test', 1, '2026-01-01T00:00:00Z')",
                (project_id,),
            )
            moment_id = int(cursor.lastrowid)
            moments.append(moment_id)
            conn.executemany(
                "INSERT INTO moment_images(moment_id, image_id, position) VALUES (?, ?, ?)",
                [(moment_id, image_id, position) for position, image_id in enumerate(moment_images)],
            )
        album_cursor = conn.execute(
            "INSERT INTO albums(project_id, title, created_at, updated_at) VALUES (?, 'test', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')",
            (project_id,),
        )
        album_id = int(album_cursor.lastrowid)
        conn.execute(
            "INSERT INTO album_images(album_id, image_id, position, selection_reason_json, user_locked) VALUES (?, ?, 0, '{\"user_locked\": true}', 1)",
            (album_id, ids[1]),
        )
        for image_id, score in zip(ids, (0.95, 0.90, 0.90, 0.20)):
            conn.execute(
                "INSERT INTO image_scores(image_id, profile_id, score_type, score, scope_type, scope_id, explanation_json, created_at) VALUES (?, 'general', 'overall', ?, 'image', ?, ?, '2026-01-01T00:00:00Z')",
                (
                    image_id,
                    score,
                    image_id,
                    json.dumps({"scoring_revision": 3, "ranking_eligible": True}),
                ),
            )
        conn.commit()

    curator = AlbumCurator(str(db_path))
    vectors = {ids[0]: [1.0, 0.0], ids[1]: [0.99, 0.01], ids[2]: [0.0, 1.0], ids[3]: [1.0, 1.0]}
    selection = curator.select(moments, 2, embeddings=vectors)
    assert [item["image_id"] for item in selection] == [ids[0], ids[2]]
    assert all(json.loads(item["selection_reason_json"])["method"] == "mmr" for item in selection)

    locked_selection = curator.curate_album(album_id, moments, 1, locked_image_ids=set(), mmr_lambda=0.7)
    assert [item["image_id"] for item in locked_selection] == [ids[1]]
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("SELECT image_id, user_locked, selection_reason_json FROM album_images WHERE album_id=?", (album_id,)).fetchall()
    assert rows[0][0:2] == (ids[1], 1)
    assert json.loads(rows[0][2])["user_locked"] is True

    with sqlite3.connect(db_path) as conn:
        conn.execute("UPDATE image_scores SET explanation_json='{}'")
        conn.commit()
    unscored_selection = curator.select(
        moments, 2, locked_image_ids={ids[1]}, embeddings=vectors
    )
    assert [item["image_id"] for item in unscored_selection] == [ids[1]]


def test_evaluation_metrics_and_labelled_folder_runner(tmp_path: Path) -> None:
    assert pairwise_clustering_f1([["a", "b"], ["c"]], [["a", "b"], ["c"]])["f1"] == 1.0
    assert album_redundancy([1, 2, 3], {(1, 2): 0.95}, threshold=0.9) == pytest.approx(1 / 3)
    pairwise = pairwise_ranking_accuracy(
        [("a", "b"), ("b", "c"), ("a", "missing")],
        {"a": 0.9, "b": 0.5, "c": 0.5},
    )
    assert pairwise == {
        "accuracy": 0.75,
        "preferred_wins": 1,
        "ties": 1,
        "evaluated_pairs": 2,
        "missing_pairs": 1,
        "total_pairs": 3,
    }
    primary = primary_pick_accuracy(
        [(["a", "b"], ["a"]), (["c", "d"], ["d"])],
        {"a": 0.8, "b": 0.8, "c": 0.1, "d": 0.9},
    )
    assert primary["accuracy"] == pytest.approx(0.75)
    assert primary["evaluated_moments"] == 2

    root = tmp_path / "labelled"
    root.mkdir()
    (root / "a.jpg").write_bytes(b"a")
    (root / "b.jpg").write_bytes(b"b")
    labels = root / "labels.json"
    labels.write_text(
        json.dumps(
            {
                "clusters": [["a.jpg", "b.jpg"]],
                "preferences": [{"preferred": "a.jpg", "other": "b.jpg"}],
                "primary_picks": [
                    {"candidates": ["a.jpg", "b.jpg"], "primary": ["a.jpg"]}
                ],
            }
        ),
        encoding="utf-8",
    )
    report = EvaluationHarness().run_labelled_folder(
        root,
        labels,
        predicted_groups=[["a.jpg", "b.jpg"]],
        selected_album=["a.jpg", "b.jpg"],
        similarities={("a.jpg", "b.jpg"): 0.99},
        predicted_scores={"a.jpg": 0.9, "b.jpg": 0.4},
    )
    assert report["missing_images"] == []
    assert report["clustering"]["f1"] == 1.0
    assert report["album_redundancy"] == 1.0
    assert report["pairwise_ranking"]["accuracy"] == 1.0
    assert report["primary_pick"]["accuracy"] == 1.0
    assert report["benchmark_claim"] is None