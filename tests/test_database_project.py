from __future__ import annotations

import json
import sqlite3
import shutil
import threading
import time
from pathlib import Path

import pytest

from picpick.database.connection import create_connection
from picpick.database.migrations.runner import run_migrations
from picpick.database.project_manifest import ProjectManifest, create_project_manifest, open_project_manifest
from picpick.database.writer import SQLiteWriter


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "picpick.db"


def test_fresh_db_migrates(db_path: Path) -> None:
    run_migrations(db_path)

    with sqlite3.connect(db_path) as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            )
        }
        assert "schema_migrations" in tables
        assert "projects" in tables
        assert "images" in tables
        assert "event_images" in tables
        assert "moment_review_labels" in tables
        assert "face_identity_pair_reviews" in tables
        assert "face_identity_group_merge_backups" in tables
        assert "face_identity_group_merge_overrides" in tables
        assert "face_identity_group_merge_reviews" in tables

        row = conn.execute(
            "SELECT version FROM schema_migrations ORDER BY version DESC LIMIT 1"
        ).fetchone()
        assert row is not None and row[0] == 10
        image_columns = {
            column[1] for column in conn.execute("PRAGMA table_info(images)")
        }
        derivative_columns = {
            column[1] for column in conn.execute("PRAGMA table_info(image_derivatives)")
        }
        face_columns = {
            column[1] for column in conn.execute("PRAGMA table_info(faces)")
        }
        assert "proxy_strategy_reason" in image_columns
        assert "quality" in derivative_columns
        assert {
            "embedding_dimension",
            "embedding_dtype",
            "embedding_preprocessing_version",
        }.issubset(face_columns)


def test_running_migrations_twice_is_idempotent(db_path: Path) -> None:
    run_migrations(db_path)
    run_migrations(db_path)

    with sqlite3.connect(db_path) as conn:
        count = conn.execute("SELECT COUNT(*) FROM schema_migrations").fetchone()[0]
        assert count == 10


def test_reviewed_face_group_merge_migration_upgrades_schema_nine(tmp_path: Path) -> None:
    source_migrations = Path(__file__).parents[1] / "picpick" / "database" / "migrations"
    prior_migrations = tmp_path / "prior-migrations"
    prior_migrations.mkdir()
    for migration in source_migrations.glob("000[1-9]_*.sql"):
        shutil.copyfile(migration, prior_migrations / migration.name)

    db_path = tmp_path / "picpick.db"
    assert run_migrations(db_path, prior_migrations) == 9
    assert run_migrations(db_path, source_migrations) == 1

    with sqlite3.connect(db_path) as conn:
        version = conn.execute(
            "SELECT MAX(version) FROM schema_migrations"
        ).fetchone()[0]
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
    assert version == 10
    assert "face_identity_group_merge_backups" in tables
    assert "face_identity_group_merge_overrides" in tables
    assert "face_identity_group_merge_reviews" in tables


def test_hold_decision_migration_preserves_existing_decisions(tmp_path: Path) -> None:
    source_migrations = Path(__file__).parents[1] / "picpick" / "database" / "migrations"
    migrations_dir = tmp_path / "migrations"
    migrations_dir.mkdir()
    for migration in source_migrations.glob("000[1-8]_*.sql"):
        shutil.copyfile(migration, migrations_dir / migration.name)

    db_path = tmp_path / "picpick.db"
    run_migrations(db_path, migrations_dir)
    now = "2026-12-02T00:00:00Z"
    with create_connection(db_path) as conn:
        conn.execute(
            """INSERT INTO projects(
                   id, name, root_path, cache_path, created_at, updated_at,
                   settings_json, schema_version, status
               ) VALUES ('test-project', 'Test', 'library', 'cache', ?, ?, '{}', 1, 'active')""",
            (now, now),
        )
        conn.execute(
            """INSERT INTO images(
                   project_id, canonical_path, relative_path, file_name, folder_rel,
                   extension, file_size, mtime_ns, source_kind, proxy_strategy,
                   first_seen_at, last_seen_at, file_state
               ) VALUES (
                   'test-project', 'library/photo.jpg', 'photo.jpg', 'photo.jpg', '',
                   '.jpg', 1, 1, 'original', 'use_as_is', ?, ?, 'present'
               )""",
            (now, now),
        )
        conn.execute(
            """INSERT INTO current_decisions(image_id, decision, source, updated_at)
               VALUES (1, 'pick', 'user', ?)""",
            (now,),
        )
        conn.commit()

    shutil.copyfile(
        source_migrations / "0009_hold_decisions.sql",
        migrations_dir / "0009_hold_decisions.sql",
    )
    assert run_migrations(db_path, migrations_dir) == 1

    with create_connection(db_path) as conn:
        assert tuple(
            conn.execute(
                "SELECT decision, source FROM current_decisions WHERE image_id=1"
            ).fetchone()
        ) == ("pick", "user")
        conn.execute(
            """UPDATE current_decisions
               SET decision='hold', updated_at=? WHERE image_id=1""",
            (now,),
        )
        conn.commit()
        assert tuple(
            conn.execute(
                "SELECT decision FROM current_decisions WHERE image_id=1"
            ).fetchone()
        ) == ("hold",)


def test_newer_version_db_is_refused(db_path: Path) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT, description TEXT)")
        conn.execute(
            "INSERT INTO schema_migrations(version, applied_at, description) VALUES (999, '2026-01-01T00:00:00Z', 'future')"
        )
        conn.commit()

    with pytest.raises(RuntimeError, match="newer"):
        run_migrations(db_path)


def test_failed_migration_rolls_back_schema_and_version(tmp_path: Path) -> None:
    migrations_dir = tmp_path / "migrations"
    migrations_dir.mkdir()
    (migrations_dir / "0001_base.sql").write_text(
        "CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT, description TEXT);\n",
        encoding="utf-8",
    )
    (migrations_dir / "0002_failing.sql").write_text(
        "CREATE TABLE should_rollback (id INTEGER PRIMARY KEY);\n"
        "INSERT INTO missing_table VALUES (1);\n",
        encoding="utf-8",
    )
    db_path = tmp_path / "picpick.db"
    with pytest.raises(sqlite3.OperationalError, match="missing_table"):
        run_migrations(db_path, migrations_dir)

    with create_connection(db_path) as conn:
        assert conn.execute(
            "SELECT MAX(version) FROM schema_migrations"
        ).fetchone()[0] == 1
        assert conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='should_rollback'"
        ).fetchone() is None


def test_manifest_round_trip(tmp_path: Path) -> None:
    root = tmp_path / "library"
    root.mkdir()

    manifest = create_project_manifest(root, settings={"theme": "dark"}, name="Wedding Shoot")
    assert manifest.schema_version == 1
    assert manifest.cache_path == root / "_picpick"
    assert manifest.root == root
    assert manifest.name == "Wedding Shoot"

    saved = open_project_manifest(root)
    assert saved == manifest
    assert saved.settings == {"theme": "dark", "proxy_profile": "balanced"}

    manifest_path = root / "picpick.project.json"
    assert manifest_path.exists()
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert payload["settings"]["theme"] == "dark"
    assert payload["name"] == "Wedding Shoot"


def test_writer_serializes_concurrent_submits(tmp_path: Path) -> None:
    db_path = tmp_path / "writer.db"
    writer = SQLiteWriter(db_path)

    def do_work(value: int) -> int:
        with sqlite3.connect(db_path) as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS test_values (value INTEGER)")
            conn.execute("INSERT INTO test_values(value) VALUES (?)", (value,))
            conn.commit()
        time.sleep(0.05)
        return value * 2

    futures = [writer.submit(do_work, index) for index in range(5)]
    results = [future.result() for future in futures]

    assert results == [0, 2, 4, 6, 8]
    with sqlite3.connect(db_path) as conn:
        count = conn.execute("SELECT COUNT(*) FROM test_values").fetchone()[0]
        assert count == 5

    writer.shutdown(wait=True)


def test_foreign_keys_are_enforced(tmp_path: Path) -> None:
    db_path = tmp_path / "fk.db"
    with create_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE projects (
                id TEXT PRIMARY KEY,
                root_path TEXT NOT NULL,
                cache_path TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                settings_json TEXT NOT NULL DEFAULT '{}',
                schema_version INTEGER NOT NULL,
                status TEXT NOT NULL DEFAULT 'active'
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE images (
                id INTEGER PRIMARY KEY,
                project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                canonical_path TEXT NOT NULL,
                relative_path TEXT NOT NULL,
                file_name TEXT NOT NULL,
                extension TEXT NOT NULL,
                file_size INTEGER NOT NULL,
                mtime_ns INTEGER NOT NULL,
                first_seen_at TEXT NOT NULL,
                last_seen_at TEXT NOT NULL,
                file_state TEXT NOT NULL DEFAULT 'present'
            )
            """
        )
        conn.commit()

    with pytest.raises(sqlite3.IntegrityError):
        with create_connection(db_path) as conn:
            conn.execute(
                "INSERT INTO images(project_id, canonical_path, relative_path, file_name, extension, file_size, mtime_ns, first_seen_at, last_seen_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("missing-project", "/tmp/ghost.jpg", "ghost.jpg", "ghost.jpg", ".jpg", 12, 1, "2026-01-01T00:00:00Z", "2026-01-01T00:00:00Z"),
            )
            conn.commit()
