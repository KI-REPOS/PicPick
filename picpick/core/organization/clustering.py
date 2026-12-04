from __future__ import annotations

import math
from typing import Any, Iterable

SIM_DIST = 0.14
GAP_SEC = 12.0
TIME_W = 0.5
TIME_SCALE = 60.0


def _cosine_distance(left: Iterable[float], right: Iterable[float]) -> float:
    a = list(left)
    b = list(right)
    if not a or not b:
        return 1.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0.0 or nb == 0.0:
        return 1.0
    return 1.0 - (dot / (na * nb))


def legacy_cluster(images: list[dict[str, Any]], *, embeddings: dict[int, list[float]] | None = None) -> list[list[dict[str, Any]]]:
    embeddings = embeddings or {}
    ordered = sorted(images, key=lambda row: float(row.get("captured_at") or 0.0))
    groups: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []

    for image in ordered:
        if not current:
            current = [image]
            continue
        previous = current[-1]
        prev_ts = float(previous.get("captured_at") or 0.0)
        ts = float(image.get("captured_at") or 0.0)
        gap = abs(ts - prev_ts)
        dist = 0.0
        if previous.get("id") in embeddings and image.get("id") in embeddings:
            dist = _cosine_distance(embeddings[previous["id"]], embeddings[image["id"]])
        if gap <= GAP_SEC and dist <= SIM_DIST:
            current.append(image)
        else:
            groups.append(current)
            current = [image]
    if current:
        groups.append(current)
    return groups


def legacy_cluster_moments(images: list[dict[str, Any]], *, project_id: str, db_path: str | None = None) -> list[int]:
    groups = legacy_cluster(images)
    created: list[int] = []
    if db_path is None:
        return created
    import sqlite3
    with sqlite3.connect(db_path) as conn:
        for group in groups:
            if not group:
                continue
            moment = conn.execute(
                "INSERT INTO moments(project_id, title, start_at, end_at, grouping_method, confidence, user_locked, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    project_id,
                    f"legacy-{group[0].get('id', 0)}",
                    float(group[0].get("captured_at") or 0.0),
                    float(group[-1].get("captured_at") or 0.0),
                    "legacy_12s_clip",
                    1.0,
                    0,
                    __import__("datetime").datetime.now(__import__("datetime").timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                ),
            )
            moment_id = moment.lastrowid
            created.append(moment_id)
            for index, image in enumerate(group):
                conn.execute(
                    "INSERT OR IGNORE INTO moment_images(moment_id, image_id, position, membership_source) VALUES (?, ?, ?, ?)",
                    (moment_id, int(image["id"]), index, "model"),
                )
        conn.commit()
    return created


__all__ = ["SIM_DIST", "GAP_SEC", "TIME_W", "TIME_SCALE", "legacy_cluster", "legacy_cluster_moments"]
