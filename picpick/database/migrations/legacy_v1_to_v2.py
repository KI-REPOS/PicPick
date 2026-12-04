from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from picpick.database.connection import create_connection


def migrate_legacy_db(
    legacy_db_path: str | Path,
    target_db_path: str | Path,
    *,
    project_id: str,
    root_path: str | Path,
    cache_path: str | Path,
) -> dict[str, Any]:
    legacy_db = Path(legacy_db_path)
    target_db = Path(target_db_path)
    root = Path(root_path)
    cache = Path(cache_path)
    target_db.parent.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "counts": {"images": 0, "moments": 0, "faces": 0},
        "validation_errors": [],
        "pick_mismatch": False,
        "legacy_ids": [],
        "paths": [],
    }

    with sqlite3.connect(legacy_db) as conn:
        rows = conn.execute(
            "SELECT id, path, user_pick, auto_pick, cluster_id, ts, faces, emb FROM photos ORDER BY id"
        ).fetchall()

    if not rows:
        with create_connection(target_db) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS projects (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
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
                "INSERT INTO projects(id, name, root_path, cache_path, created_at, updated_at, settings_json, schema_version, status) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'active')",
                (
                    project_id,
                    "Migrated legacy project",
                    str(root),
                    str(cache),
                    datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    json.dumps({"migration_source": str(legacy_db)}),
                    1,
                ),
            )
            conn.commit()
        return report

    with create_connection(target_db) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS projects (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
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
            "INSERT OR IGNORE INTO projects(id, name, root_path, cache_path, created_at, updated_at, settings_json, schema_version, status) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'active')",
            (
                project_id,
                "Migrated legacy project",
                str(root),
                str(cache),
                datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                json.dumps({"migration_source": str(legacy_db)}),
                1,
            ),
        )
        conn.execute("CREATE TABLE IF NOT EXISTS current_decisions (image_id INTEGER PRIMARY KEY, decision TEXT NOT NULL, source TEXT NOT NULL DEFAULT 'user', updated_at TEXT NOT NULL)")
        conn.execute("CREATE TABLE IF NOT EXISTS user_feedback (id INTEGER PRIMARY KEY, image_id INTEGER NOT NULL, feedback_type TEXT NOT NULL, value_json TEXT NOT NULL, source TEXT NOT NULL DEFAULT 'user', created_at TEXT NOT NULL)")
        conn.execute("CREATE TABLE IF NOT EXISTS recommendations (image_id INTEGER NOT NULL, profile_id TEXT NOT NULL DEFAULT 'general', recommended INTEGER NOT NULL, reason_json TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL, PRIMARY KEY(image_id, profile_id))")
        conn.execute("CREATE TABLE IF NOT EXISTS moments (id INTEGER PRIMARY KEY, project_id TEXT NOT NULL, title TEXT, start_at REAL, end_at REAL, grouping_method TEXT NOT NULL, confidence REAL, user_locked INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL)")
        conn.execute("CREATE TABLE IF NOT EXISTS legacy_cluster_map (legacy_cluster_id INTEGER PRIMARY KEY, moment_id INTEGER NOT NULL)")
        conn.execute("CREATE TABLE IF NOT EXISTS faces (id INTEGER PRIMARY KEY, image_id INTEGER NOT NULL, bbox_json TEXT NOT NULL, created_at TEXT NOT NULL)")
        conn.execute("CREATE TABLE IF NOT EXISTS image_scores (id INTEGER PRIMARY KEY, image_id INTEGER NOT NULL, profile_id TEXT NOT NULL DEFAULT 'general', score_type TEXT NOT NULL, score REAL, rank_in_scope INTEGER, flags_json TEXT NOT NULL DEFAULT '[]', created_at TEXT NOT NULL)")

        for row in rows:
            image_id, path, user_pick, auto_pick, cluster_id, ts, faces_json, emb = row
            report["legacy_ids"].append(int(image_id))
            report["paths"].append(str(path))
            if user_pick is not None:
                decision = "pick" if int(user_pick) == 1 else "reject"
                conn.execute(
                    "INSERT INTO current_decisions(image_id, decision, source, updated_at) VALUES (?, ?, 'user', ?) ON CONFLICT(image_id) DO UPDATE SET decision=excluded.decision, source='user', updated_at=excluded.updated_at",
                    (int(image_id), decision, datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")),
                )
                conn.execute(
                    "INSERT INTO user_feedback(image_id, feedback_type, value_json, source, created_at) VALUES (?, ?, ?, 'user', ?)",
                    (int(image_id), "pick" if int(user_pick) == 1 else "reject", json.dumps(int(user_pick)), datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")),
                )
            if auto_pick is not None:
                conn.execute(
                    "INSERT INTO recommendations(image_id, profile_id, recommended, reason_json, created_at) VALUES (?, 'general', ?, ?, ?)",
                    (int(image_id), int(auto_pick), json.dumps({"source": "legacy_auto_pick"}), datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")),
                )
            if cluster_id is not None:
                moment_id = int(cluster_id) + 1000
                conn.execute(
                    "INSERT OR IGNORE INTO moments(id, project_id, title, start_at, end_at, grouping_method, confidence, user_locked, created_at) VALUES (?, ?, ?, ?, ?, 'legacy_12s_clip', 1.0, 0, ?)",
                    (moment_id, project_id, f"legacy-moment-{cluster_id}", float(ts or 0), float(ts or 0), datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")),
                )
                conn.execute("INSERT OR IGNORE INTO legacy_cluster_map(legacy_cluster_id, moment_id) VALUES (?, ?)", (int(cluster_id), moment_id))
            if faces_json is not None:
                try:
                    payload = json.loads(faces_json)
                    if isinstance(payload, dict):
                        boxes = payload.get("bbox")
                        if isinstance(boxes, list) and len(boxes) == 4:
                            x0, y0, x1, y1 = [float(value) for value in boxes]
                            x0 = min(max(x0, 0.0), 1.0)
                            y0 = min(max(y0, 0.0), 1.0)
                            x1 = min(max(x1, 0.0), 1.0)
                            y1 = min(max(y1, 0.0), 1.0)
                            conn.execute(
                                "INSERT INTO faces(id, image_id, bbox_json, created_at) VALUES (?, ?, ?, ?)",
                                (int(image_id), int(image_id), json.dumps({"bbox": [x0, y0, x1, y1]}), datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")),
                            )
                except (TypeError, ValueError, json.JSONDecodeError):
                    report["validation_errors"].append(f"invalid face blob for image {image_id}")
            if emb is not None and (len(emb) == 0 or len(emb) % 2 != 0):
                report["validation_errors"].append(f"invalid blob length for image {image_id}")

        report["counts"]["images"] = len(rows)
        report["counts"]["moments"] = conn.execute("SELECT COUNT(*) FROM moments").fetchone()[0]
        report["counts"]["faces"] = conn.execute("SELECT COUNT(*) FROM faces").fetchone()[0]
        report["pick_mismatch"] = bool(report["validation_errors"])
        conn.commit()

    return report


__all__ = ["migrate_legacy_db"]
