from __future__ import annotations

import hashlib
import json
import sqlite3
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from picpick.core.preprocessing import DerivativeBuilder
from picpick.core.ingestion.scanner import LibraryScanner, ScanSummary
from picpick.core.metadata.reader import ImageMetadata, MetadataReader
from picpick.core.probing.folder import FolderProfiler, strategy_for
from picpick.database.migrations.runner import run_migrations
from picpick.database.repositories.projects import ProjectRecord, ProjectRepository


def _ensure_project(db_path: Path, project_id: str = "proj-123") -> None:
    run_migrations(db_path)
    repo = ProjectRepository(db_path)
    repo.upsert(
        ProjectRecord(
            id=project_id,
            name="Scanner Test",
            root_path=str(db_path.parent),
            cache_path=str(db_path.parent / "_picpick"),
            created_at="2026-01-01T00:00:00Z",
            updated_at="2026-01-01T00:00:00Z",
            settings_json={"theme": "dark"},
            schema_version=1,
            status="active",
        )
    )


def _write_image(path: Path, *, size: tuple[int, int], color: tuple[int, int, int] = (255, 0, 0)) -> None:
    image = Image.new("RGB", size, color=color)
    image.save(path, format="JPEG", quality=90)


def test_scan_detects_new_changed_missing_and_unchanged(tmp_path: Path) -> None:
    root = tmp_path / "library"
    root.mkdir()
    db_path = tmp_path / "picpick.db"
    _ensure_project(db_path)

    one = root / "one.jpg"
    two = root / "two.jpg"
    missing = root / "missing.jpg"
    _write_image(one, size=(100, 100))
    _write_image(two, size=(200, 200))
    _write_image(missing, size=(150, 150))

    scanner = LibraryScanner(db_path=db_path)
    first = scanner.scan(root, project_id="proj-123")
    assert first.new == 3
    assert first.unchanged == 0

    _write_image(one, size=(120, 120))
    missing.unlink()

    second = scanner.scan(root, project_id="proj-123")
    assert second.new == 0
    assert second.changed == 1
    assert second.missing == 1
    assert second.unchanged == 1

    with sqlite3.connect(db_path) as conn:
        row = conn.execute("SELECT file_state FROM images WHERE canonical_path=?", (str(one.resolve()),)).fetchone()
        assert row is not None and row[0] == "present"
        missing_row = conn.execute("SELECT COUNT(*) FROM images WHERE canonical_path=?", (str((root / 'missing.jpg').resolve()),)).fetchone()[0]
        assert missing_row == 1


def test_scan_and_preprocess_proxy_large_dimensions_not_large_file_size(tmp_path: Path) -> None:
    root = tmp_path / "library"
    root.mkdir()
    large_dimensions = root / "large-dimensions.jpg"
    Image.new("RGB", (3000, 1800), color=(40, 90, 130)).save(large_dimensions, format="JPEG", quality=90)

    large_file = root / "large-file.jpg"
    pixels = np.random.default_rng(1729).integers(0, 256, (2560, 2560, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(large_file, format="JPEG", quality=100, subsampling=0)
    assert large_file.stat().st_size > 16 * 1024 * 1024

    db_path = tmp_path / "picpick.db"
    cache_dir = tmp_path / "_picpick"
    _ensure_project(db_path)
    original_hashes = {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (large_dimensions, large_file)
    }

    summary = LibraryScanner(db_path).scan(root, project_id="proj-123")
    assert summary.new == 2
    with sqlite3.connect(db_path) as conn:
        strategies = {
            Path(path).name: strategy
            for path, strategy in conn.execute(
                "SELECT canonical_path, proxy_strategy FROM images WHERE project_id=?",
                ("proj-123",),
            )
        }
    assert strategies == {
        "large-dimensions.jpg": "generate_proxy",
        "large-file.jpg": "use_as_is",
    }

    builder = DerivativeBuilder(db_path, cache_dir)
    proxy_result = builder.build_for_image(
        _image_id(db_path, large_dimensions),
        large_dimensions,
    )
    as_is_result = builder.build_for_image(
        _image_id(db_path, large_file),
        large_file,
    )

    with Image.open(proxy_result["proxy_path"]) as proxy:
        assert max(proxy.size) == 2048
    assert proxy_result["created"] is True
    assert as_is_result["proxy_path"] is None
    assert not (cache_dir / "derivatives" / f"{_image_id(db_path, large_file):05d}.jpg").exists()
    with Image.open(as_is_result["thumb_path"]) as thumb:
        assert max(thumb.size) <= 384
    assert {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in original_hashes
    } == original_hashes


def _image_id(db_path: Path, image_path: Path) -> int:
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT id FROM images WHERE canonical_path=?",
            (str(image_path.resolve()),),
        ).fetchone()
    assert row is not None
    return int(row[0])


def test_modified_file_reflags_only_that_image(tmp_path: Path) -> None:
    root = tmp_path / "library"
    root.mkdir()
    db_path = tmp_path / "picpick.db"
    _ensure_project(db_path)

    file_a = root / "a.jpg"
    file_b = root / "b.jpg"
    _write_image(file_a, size=(150, 150))
    _write_image(file_b, size=(150, 150))

    scanner = LibraryScanner(db_path=db_path)
    scanner.scan(root, project_id="proj-123")
    _write_image(file_a, size=(180, 180))

    summary = scanner.scan(root, project_id="proj-123")
    assert summary.changed == 1
    assert summary.new == 0
    assert summary.unchanged == 1

    with sqlite3.connect(db_path) as conn:
        state = conn.execute("SELECT file_state FROM images WHERE canonical_path=?", (str(file_a.resolve()),)).fetchone()[0]
        assert state == "present"
        other = conn.execute("SELECT file_state FROM images WHERE canonical_path=?", (str(file_b.resolve()),)).fetchone()[0]
        assert other == "present"


def test_corrupt_file_is_reported_as_skipped(tmp_path: Path) -> None:
    root = tmp_path / "library"
    root.mkdir()
    bad = root / "bad.jpg"
    bad.write_bytes(b"not-a-valid-image")
    db_path = tmp_path / "picpick.db"
    _ensure_project(db_path)

    scanner = LibraryScanner(db_path=db_path)
    summary = scanner.scan(root, project_id="proj-123")

    assert summary.skipped == 1
    with sqlite3.connect(db_path) as conn:
        count = conn.execute("SELECT COUNT(*) FROM skipped_files WHERE reason='unsupported_format'").fetchone()[0]
        assert count == 1


def test_scan_ignores_project_manifest_file(tmp_path: Path) -> None:
    root = tmp_path / "library"
    root.mkdir()
    (root / "picpick.project.json").write_text("{}", encoding="utf-8")
    db_path = tmp_path / "picpick.db"
    _ensure_project(db_path)

    summary = LibraryScanner(db_path).scan(root, project_id="proj-123")

    assert summary.skipped == 0
    with sqlite3.connect(db_path) as conn:
        count = conn.execute("SELECT COUNT(*) FROM skipped_files").fetchone()[0]
    assert count == 0


def test_folder_prober_and_strategy_enforcement(tmp_path: Path) -> None:
    root = tmp_path / "library"
    root.mkdir()
    sub_small = root / "small"
    sub_large = root / "large"
    sub_small.mkdir()
    sub_large.mkdir()

    _write_image(sub_small / "a.jpg", size=(1200, 900))
    _write_image(sub_small / "b.jpg", size=(1400, 1000))
    _write_image(sub_large / "big.jpg", size=(5000, 4000))

    db_path = tmp_path / "picpick.db"
    _ensure_project(db_path)

    profiler = FolderProfiler(db_path=db_path)
    profiles = profiler.probe_folder(root, project_id="proj-123")
    assert any(profile["folder_rel"] == "small" and profile["detected_strategy"] == "use_as_is" for profile in profiles)
    assert any(profile["folder_rel"] == "large" and profile["detected_strategy"] == "generate_proxy" for profile in profiles)
    assert all(profile["has_exif_time_ratio"] == 0.0 for profile in profiles)
    assert all("low_exif_time_ratio" in json.loads(profile["warnings_json"]) for profile in profiles)

    image = {"width": 5000, "height": 4000, "orientation": 1}
    profile = {"user_override": None, "detected_strategy": "use_as_is"}
    assert strategy_for(image, profile) == "generate_proxy"
    assert strategy_for(image, {"user_override": "use_as_is"}) == "generate_proxy"


def test_metadata_reader_preserves_exif_then_mtime_fallback(tmp_path: Path) -> None:
    root = tmp_path / "library"
    root.mkdir()
    path = root / "meta.jpg"
    _write_image(path, size=(200, 150), color=(10, 20, 30))

    with sqlite3.connect(db_path := tmp_path / "picpick.db") as conn:
        conn.execute("CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT, description TEXT)")
        conn.execute("INSERT INTO schema_migrations(version, applied_at, description) VALUES (1, '2026-01-01T00:00:00Z', 'bootstrap')")
        conn.commit()

    reader = MetadataReader()
    metadata = reader.read(path)
    assert metadata.captured_at_source == "mtime"
    assert metadata.captured_at_timezone_known is True
    assert metadata.orientation in {1, 6}
    assert metadata.camera_make in {None, ""} or isinstance(metadata.camera_make, str)


def test_metadata_reader_uses_exif_ifd_offset_and_stable_timezone_fallback(
    tmp_path: Path,
    monkeypatch,
) -> None:
    path = tmp_path / "nested-exif.jpg"
    _write_image(path, size=(200, 150))

    class FakeExif(dict):
        def get_ifd(self, ifd: int) -> dict[int, str]:
            assert ifd == 34665
            return {
                36867: "2020:01:02 03:04:05",
                36880: "+05:30",
                37521: "123",
            }

    monkeypatch.setattr(Image.Image, "getexif", lambda _image: FakeExif())
    metadata = MetadataReader().read(path)
    expected = datetime(
        2020, 1, 2, 3, 4, 5, 123000, tzinfo=timezone(timedelta(hours=5, minutes=30))
    ).timestamp()
    assert metadata.captured_at == expected
    assert metadata.captured_at_source == "exif"
    assert metadata.captured_at_timezone_known is True

    class ExifWithoutOffset(dict):
        def get_ifd(self, ifd: int) -> dict[int, str]:
            return {36867: "2020:01:02 03:04:05"}

    monkeypatch.setattr(Image.Image, "getexif", lambda _image: ExifWithoutOffset())
    metadata = MetadataReader().read(path)
    expected_without_offset = datetime(2020, 1, 2, 3, 4, 5, tzinfo=timezone.utc).timestamp()
    assert metadata.captured_at == expected_without_offset
    assert metadata.captured_at_source == "exif"
    assert metadata.captured_at_timezone_known is False


def test_capture_time_and_proxy_migrations_update_legacy_rows(tmp_path: Path) -> None:
    migrations_dir = tmp_path / "migrations"
    migrations_dir.mkdir()
    source_migrations = Path(__file__).parents[1] / "picpick" / "database" / "migrations"
    for migration_name in ("0001_initial.sql", "0002_event_membership.sql"):
        shutil.copyfile(source_migrations / migration_name, migrations_dir / migration_name)

    db_path = tmp_path / "legacy-schema.db"
    run_migrations(db_path, migrations_dir)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """INSERT INTO projects(id,name,root_path,cache_path,created_at,updated_at,schema_version)
               VALUES ('p','p', '.', '.', '2026-01-01T00:00:00Z','2026-01-01T00:00:00Z',1)"""
        )
        image_cursor = conn.execute(
            """INSERT INTO images(
                   project_id,canonical_path,relative_path,file_name,extension,file_size,mtime_ns,
                   captured_at,captured_at_source,first_seen_at,last_seen_at
               ) VALUES ('p','legacy.jpg','legacy.jpg','legacy.jpg','.jpg',1,1,123,'exif',
                         '2026-01-01T00:00:00Z','2026-01-01T00:00:00Z')"""
        )
        conn.execute(
            """INSERT INTO image_derivatives(
                   image_id,derivative_type,relative_path,is_original,width,height,format,
                   source_fingerprint,preprocessing_version,created_at
               ) VALUES (?, 'proxy', 'legacy-path', 0, 100, 80, 'jpg',
                         '1:1', 'v1-2048-384', '2026-01-01T00:00:00Z')""",
            (image_cursor.lastrowid,),
        )
        conn.commit()

    run_migrations(db_path)
    with sqlite3.connect(db_path) as conn:
        source, timezone_known = conn.execute(
            "SELECT captured_at_source,captured_at_timezone_known FROM images WHERE canonical_path='legacy.jpg'"
        ).fetchone()
        proxy_path, proxy_quality = conn.execute(
            "SELECT relative_path,quality FROM image_derivatives WHERE image_id=? AND derivative_type='proxy'",
            (image_cursor.lastrowid,),
        ).fetchone()
    assert source == "legacy_local"
    assert timezone_known == 0
    assert proxy_path == "derivatives/00001.jpg"
    assert proxy_quality == 88


def test_rescan_does_not_touch_decisions(tmp_path: Path) -> None:
    root = tmp_path / "library"
    root.mkdir()
    db_path = tmp_path / "picpick.db"
    _ensure_project(db_path)
    image_path = root / "photo.jpg"
    _write_image(image_path, size=(300, 200))

    scanner = LibraryScanner(db_path=db_path)
    scanner.scan(root, project_id="proj-123")

    with sqlite3.connect(db_path) as conn:
        image_id = conn.execute("SELECT id FROM images WHERE canonical_path=?", (str(image_path.resolve()),)).fetchone()[0]
        conn.execute(
            "INSERT INTO current_decisions(image_id, decision, source, updated_at) VALUES (?, 'pick', 'user', '2026-01-01T00:00:00Z')",
            (image_id,),
        )
        conn.commit()

    scanner.scan(root, project_id="proj-123")

    with sqlite3.connect(db_path) as conn:
        row = conn.execute("SELECT decision FROM current_decisions WHERE image_id=?", (image_id,)).fetchone()
        assert row is not None and row[0] == "pick"
