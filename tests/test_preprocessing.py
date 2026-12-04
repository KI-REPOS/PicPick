from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

from PIL import Image, ImageOps

from picpick.core.preprocessing import DerivativeBuilder
from picpick.core.ingestion.scanner import LibraryScanner
from picpick.core.export.service import ExportService
from picpick.core.projects.compatibility import CompatibilityService
from picpick.core.projects.progress import ProjectProgressService
from picpick.database.migrations.runner import run_migrations
from picpick.workers.stages import PreprocessStageHandler


def _ensure_project(db_path: Path, project_id: str = "proj-prep") -> None:
    run_migrations(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO projects(
                id, name, root_path, cache_path, created_at, updated_at, settings_json, schema_version, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                project_id,
                "proj",
                str(db_path.parent),
                str(db_path.parent / "_picpick"),
                "2026-01-01T00:00:00Z",
                "2026-01-01T00:00:00Z",
                "{}",
                1,
                "active",
            ),
        )
        conn.commit()


def _write_jpeg(path: Path, *, size: tuple[int, int], color: tuple[int, int, int] = (255, 0, 0)) -> None:
    image = Image.new("RGB", size, color=color)
    image.save(path, format="JPEG", quality=90)


def test_generate_proxy_produces_expected_sizes_and_rotates_exif(tmp_path: Path) -> None:
    root = tmp_path / "library"
    root.mkdir()
    cache_dir = tmp_path / "_picpick"
    db_path = tmp_path / "picpick.db"
    _ensure_project(db_path)

    src = root / "orient.jpg"
    image = Image.new("RGB", (1200, 800), color=(0, 255, 0))
    exif = Image.Exif()
    exif[274] = 6
    image.save(src, format="JPEG", exif=exif, quality=90)

    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "INSERT INTO images(project_id, canonical_path, relative_path, file_name, folder_rel, extension, file_size, mtime_ns, width, height, captured_at, captured_at_source, source_kind, proxy_strategy, first_seen_at, last_seen_at, file_state) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "proj-prep",
                str(src.resolve()),
                "orient.jpg",
                "orient.jpg",
                "",
                ".jpg",
                src.stat().st_size,
                src.stat().st_mtime_ns,
                1200,
                800,
                1.0,
                "mtime",
                "unknown",
                "use_as_is",
                "2026-01-01T00:00:00Z",
                "2026-01-01T00:00:00Z",
                "present",
            ),
        )
        conn.commit()
        image_id = conn.execute("SELECT id FROM images WHERE canonical_path=?", (str(src.resolve()),)).fetchone()[0]

    builder = DerivativeBuilder(db_path=db_path, cache_dir=cache_dir)
    builder.generate_proxy(image_id, src)

    with sqlite3.connect(db_path) as conn:
        proxy_row = conn.execute(
            "SELECT relative_path, is_original, width, height, preprocessing_version, quality FROM image_derivatives WHERE image_id=? AND derivative_type='proxy'",
            (image_id,),
        ).fetchone()
        assert proxy_row is not None
        assert proxy_row[0].endswith(".jpg")
        assert proxy_row[1] == 0
        assert max(proxy_row[2], proxy_row[3]) <= 2048
        assert max(proxy_row[2], proxy_row[3]) >= 1200
        assert proxy_row[4] == "v1-2048-384"
        assert proxy_row[5] == 88

    proxy_path = cache_dir / "derivatives" / f"{image_id:05d}.jpg"
    assert proxy_path.exists()
    proxy = Image.open(proxy_path)
    assert max(proxy.size) <= 2048

    expected = Image.new("RGB", (3, 2))
    exif = Image.Exif()
    exif[274] = 6
    expected_path = tmp_path / "expected-orient.jpg"
    expected.save(expected_path, exif=exif)
    rotated = ImageOps.exif_transpose(Image.open(expected_path))
    assert rotated.size == (2, 3)


def test_use_as_is_skips_proxy_and_keeps_thumb_only(tmp_path: Path) -> None:
    root = tmp_path / "library"
    root.mkdir()
    cache_dir = tmp_path / "_picpick"
    db_path = tmp_path / "picpick.db"
    _ensure_project(db_path)

    src = root / "as-is.jpg"
    _write_jpeg(src, size=(400, 300))

    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "INSERT INTO images(project_id, canonical_path, relative_path, file_name, folder_rel, extension, file_size, mtime_ns, width, height, captured_at, captured_at_source, source_kind, proxy_strategy, first_seen_at, last_seen_at, file_state) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "proj-prep",
                str(src.resolve()),
                "as-is.jpg",
                "as-is.jpg",
                "",
                ".jpg",
                src.stat().st_size,
                src.stat().st_mtime_ns,
                400,
                300,
                1.0,
                "mtime",
                "unknown",
                "use_as_is",
                "2026-01-01T00:00:00Z",
                "2026-01-01T00:00:00Z",
                "present",
            ),
        )
        conn.commit()
        image_id = conn.execute("SELECT id FROM images WHERE canonical_path=?", (str(src.resolve()),)).fetchone()[0]

    builder = DerivativeBuilder(db_path=db_path, cache_dir=cache_dir)
    builder.use_as_is(image_id, src)

    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("SELECT is_original, derivative_type, relative_path FROM image_derivatives WHERE image_id=? ORDER BY id", (image_id,)).fetchall()
        assert len(rows) == 1
        assert rows[0][0] == 1
        assert rows[0][1] == "thumb"

    proxy_path = cache_dir / "derivatives" / f"{image_id:05d}.jpg"
    assert not proxy_path.exists()
    thumb = cache_dir / "thumbs" / f"{image_id:05d}.jpg"
    assert thumb.exists()


def test_changed_source_rebuilds_and_unchanged_is_skipped(tmp_path: Path) -> None:
    db_path = tmp_path / "picpick.db"
    cache_dir = tmp_path / "_picpick"
    _ensure_project(db_path)

    src = tmp_path / "photo.jpg"
    _write_jpeg(src, size=(200, 200), color=(10, 20, 30))
    original_hash = hashlib.sha256(src.read_bytes()).hexdigest()

    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "INSERT INTO images(project_id, canonical_path, relative_path, file_name, folder_rel, extension, file_size, mtime_ns, width, height, captured_at, captured_at_source, source_kind, proxy_strategy, first_seen_at, last_seen_at, file_state) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "proj-prep",
                str(src.resolve()),
                "photo.jpg",
                "photo.jpg",
                "",
                ".jpg",
                src.stat().st_size,
                src.stat().st_mtime_ns,
                200,
                200,
                1.0,
                "mtime",
                "unknown",
                "generate_proxy",
                "2026-01-01T00:00:00Z",
                "2026-01-01T00:00:00Z",
                "present",
            ),
        )
        conn.commit()
        image_id = conn.execute("SELECT id FROM images WHERE canonical_path=?", (str(src.resolve()),)).fetchone()[0]

    builder = DerivativeBuilder(db_path=db_path, cache_dir=cache_dir)
    first = builder.build_for_image(image_id, src)
    assert first["created"] is True

    unchanged = builder.build_for_image(image_id, src)
    assert unchanged["created"] is False
    assert unchanged["skipped"] is True

    _write_jpeg(src, size=(250, 250), color=(40, 50, 60))
    rebuilt = builder.build_for_image(image_id, src)
    assert rebuilt["created"] is True

    original_hash_after = hashlib.sha256(src.read_bytes()).hexdigest()
    assert original_hash_after != original_hash
    assert rebuilt["source_fingerprint"] != ""


def test_preprocess_stage_uses_sqlite_row_factory(tmp_path: Path) -> None:
    root = tmp_path / "library"
    root.mkdir()
    cache_dir = tmp_path / "_picpick"
    db_path = tmp_path / "picpick.db"
    _ensure_project(db_path)

    src = root / "stage.jpg"
    _write_jpeg(src, size=(400, 300))

    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "INSERT INTO images(project_id, canonical_path, relative_path, file_name, folder_rel, extension, file_size, mtime_ns, width, height, captured_at, captured_at_source, source_kind, proxy_strategy, first_seen_at, last_seen_at, file_state) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "proj-prep",
                str(src.resolve()),
                "stage.jpg",
                "stage.jpg",
                "",
                ".jpg",
                src.stat().st_size,
                src.stat().st_mtime_ns,
                400,
                300,
                1.0,
                "mtime",
                "unknown",
                "use_as_is",
                "2026-01-01T00:00:00Z",
                "2026-01-01T00:00:00Z",
                "present",
            ),
        )
        conn.commit()

    result = PreprocessStageHandler(str(db_path), str(cache_dir)).run(project_id="proj-prep", root=str(root))
    assert result["status"] == "ok"
    assert result["stage"] == "preprocess"
    assert len(result["results"]) == 1
    assert result["results"][0]["image_id"] == 1


def test_compact_preset_is_auditable_and_export_keeps_original(tmp_path: Path) -> None:
    root = tmp_path / "library"
    root.mkdir()
    db_path = tmp_path / "picpick.db"
    cache_dir = tmp_path / "_picpick"
    _ensure_project(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE projects SET settings_json=? WHERE id='proj-prep'",
            ('{"proxy_profile":"compact"}',),
        )
        conn.commit()

    source = root / "large.jpg"
    _write_jpeg(source, size=(1800, 900), color=(30, 80, 120))
    original_bytes = source.read_bytes()
    original_hash = hashlib.sha256(original_bytes).hexdigest()

    summary = LibraryScanner(db_path).scan(root, project_id="proj-prep")
    assert summary.new == 1
    with sqlite3.connect(db_path) as conn:
        image = conn.execute(
            "SELECT id, proxy_strategy, proxy_strategy_reason FROM images WHERE file_name='large.jpg'"
        ).fetchone()
    assert image == (1, "generate_proxy", "long_side_exceeds_1600_px")

    result = DerivativeBuilder(db_path, cache_dir).build_for_image(1, source)
    assert result["proxy_profile"] == "compact"
    assert result["proxy_max_dimension"] == 1600
    assert result["proxy_quality"] == 82
    proxy_path = cache_dir / "derivatives" / "00001-compact.jpg"
    with Image.open(proxy_path) as proxy:
        assert max(proxy.size) <= 1600

    with sqlite3.connect(db_path) as conn:
        derivative = conn.execute(
            """SELECT relative_path, width, height, quality, source_fingerprint,
                      preprocessing_version
               FROM image_derivatives WHERE image_id=1 AND derivative_type='proxy'"""
        ).fetchone()
        conn.execute(
            "INSERT INTO current_decisions(image_id, decision, source, updated_at) VALUES (1, 'pick', 'user', '2026-01-01T00:00:00Z')"
        )
        conn.commit()
    assert derivative[0] == "derivatives/00001-compact.jpg"
    assert max(derivative[1], derivative[2]) <= 1600
    assert derivative[3] == 82
    assert derivative[4] == f"{source.stat().st_size}:{source.stat().st_mtime_ns}"
    assert derivative[5] == "v2-compact-1600-q82-384"

    snapshot = ProjectProgressService(db_path).snapshot("proj-prep")
    assert snapshot is not None
    audit = snapshot["recent_images"][0]
    assert audit["original_bytes"] == len(original_bytes)
    assert (audit["original_width"], audit["original_height"]) == (1800, 900)
    assert audit["proxy_strategy_reason"] == "long_side_exceeds_1600_px"
    assert audit["proxy_path"] == "derivatives/00001-compact.jpg"
    assert audit["proxy_quality"] == 82
    assert audit["proxy_source_fingerprint"] == derivative[4]
    assert snapshot["proxy_settings"]["selected"]["profile"] == "compact"

    output = tmp_path / "selected"
    export = ExportService(db_path, "proj-prep", output).export("copy")
    assert export["exported"] == 1
    exported = output / "large.jpg"
    assert exported.read_bytes() == original_bytes
    assert hashlib.sha256(source.read_bytes()).hexdigest() == original_hash

    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE projects SET settings_json=? WHERE id='proj-prep'",
            ('{"proxy_profile":"balanced"}',),
        )
        conn.commit()
    LibraryScanner(db_path).scan(root, project_id="proj-prep")
    DerivativeBuilder(db_path, cache_dir).build_for_image(1, source)
    snapshot = ProjectProgressService(db_path).snapshot("proj-prep")
    assert snapshot is not None
    current = snapshot["recent_images"][0]
    assert current["proxy_strategy"] == "use_as_is"
    assert current["proxy_path"] is None
    assert CompatibilityService(db_path, "proj-prep", cache_dir).media_path("proxy", 1) == source.resolve()
    assert source.read_bytes() == original_bytes


def test_detail_preset_generates_higher_quality_proxy(tmp_path: Path) -> None:
    root = tmp_path / "library"
    root.mkdir()
    db_path = tmp_path / "picpick.db"
    cache_dir = tmp_path / "_picpick"
    _ensure_project(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE projects SET settings_json=? WHERE id='proj-prep'",
            ('{"proxy_profile":"detail"}',),
        )
        conn.commit()

    source = root / "detail.jpg"
    _write_jpeg(source, size=(3000, 1800), color=(150, 100, 40))
    original_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    LibraryScanner(db_path).scan(root, project_id="proj-prep")

    result = DerivativeBuilder(db_path, cache_dir).build_for_image(1, source)
    assert result["proxy_profile"] == "detail"
    assert result["proxy_max_dimension"] == 2560
    assert result["proxy_quality"] == 94
    with Image.open(result["proxy_path"]) as proxy:
        assert max(proxy.size) <= 2560

    with sqlite3.connect(db_path) as conn:
        quality = conn.execute(
            "SELECT quality FROM image_derivatives WHERE image_id=1 AND derivative_type='proxy'"
        ).fetchone()[0]
    assert quality == 94
    assert hashlib.sha256(source.read_bytes()).hexdigest() == original_hash
