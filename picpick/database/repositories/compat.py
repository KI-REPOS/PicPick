from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from picpick.database.connection import create_connection
from picpick.scoring import CURRENT_SCORING_REVISION


def get_clusters(db_path: str | Path, project_id: str) -> list[list[dict[str, Any]]]:
    with create_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT m.id AS moment_id, mi.position, i.id,
                   s.score, s.rank_in_scope, s.flags_json,
                   r.recommended, d.decision
            FROM moments AS m
            JOIN moment_images AS mi ON mi.moment_id=m.id
            JOIN images AS i ON i.id=mi.image_id
            LEFT JOIN (
                SELECT image_id, score, rank_in_scope, flags_json,
                       ROW_NUMBER() OVER (
                           PARTITION BY image_id
                           ORDER BY CASE profile_id WHEN 'legacy' THEN 0 ELSE 1 END,
                                    CASE score_type WHEN 'overall' THEN 0 ELSE 1 END,
                                    created_at DESC, id DESC
                       ) AS row_number
                FROM image_scores
                WHERE profile_id IN ('legacy', 'general')
            ) AS s ON s.image_id=i.id AND s.row_number=1
            LEFT JOIN (
                SELECT image_id, recommended,
                       ROW_NUMBER() OVER (
                           PARTITION BY image_id
                           ORDER BY CASE profile_id WHEN 'general' THEN 0 ELSE 1 END,
                                    created_at DESC
                       ) AS row_number
                FROM recommendations
            ) AS r ON r.image_id=i.id AND r.row_number=1
            LEFT JOIN current_decisions AS d ON d.image_id=i.id
            WHERE m.project_id=? AND i.file_state='present'
            ORDER BY m.start_at, m.id, mi.position, i.id
            """,
            (project_id,),
        ).fetchall()

    face_rows = {}
    with create_connection(db_path) as conn:
        face_rows = conn.execute(
            """SELECT image_id, face_size_px, quality_json
               FROM faces
               ORDER BY image_id, id"""
        ).fetchall()
    face_by_image: dict[int, dict[str, Any]] = {}
    for row in face_rows:
        image_id = int(row["image_id"])
        quality = _json_value(row["quality_json"], {})
        if not isinstance(quality, dict):
            quality = {}
        aggregate = face_by_image.setdefault(
            image_id,
            {"count": 0, "largest_px": 0.0, "smiles": [], "emotion": "neutral_or_unknown", "closed": None, "gaze": None},
        )
        aggregate["count"] += 1
        aggregate["largest_px"] = max(float(aggregate["largest_px"]), float(row["face_size_px"] or 0.0))
        if quality.get("smile") is not None:
            aggregate["smiles"].append(float(quality["smile"]))
        if quality.get("emotion") == "smiling":
            aggregate["emotion"] = "smiling"
        if quality.get("blink") is not None:
            aggregate["closed"] = max(float(aggregate["closed"] or 0.0), float(quality["blink"]))
        if quality.get("gaze") is not None:
            aggregate["gaze"] = max(float(aggregate["gaze"] or 0.0), float(quality["gaze"]))

    clusters_by_moment: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        flags = _json_value(row["flags_json"], [])
        if not isinstance(flags, list):
            flags = []
        decision = row["decision"]
        face = face_by_image.get(int(row["id"]), {"count": 0, "largest_px": 0.0, "smiles": [], "emotion": "neutral_or_unknown", "closed": None, "gaze": None})
        smile = max(face["smiles"]) if face["smiles"] else None
        clusters_by_moment.setdefault(int(row["moment_id"]), []).append(
            {
                "id": int(row["id"]),
                "s": row["score"],
                "r": int(row["rank_in_scope"] if row["rank_in_scope"] is not None else row["position"]),
                "a": int(row["recommended"]) if row["recommended"] is not None else 0,
                "u": 1 if decision == "pick" else 0 if decision == "reject" else None,
                "f": flags,
            }
        )
    return list(clusters_by_moment.values())


def get_v2_clusters(db_path: str | Path, project_id: str) -> list[list[dict[str, Any]]]:
    clusters = get_clusters(db_path, project_id)
    face_by_image: dict[int, dict[str, Any]] = {}
    decision_by_image: dict[int, str] = {}
    with create_connection(db_path) as conn:
        image_rows = conn.execute(
            "SELECT id, file_name, relative_path FROM images WHERE project_id=? AND file_state='present'",
            (project_id,),
        ).fetchall()
        decision_rows = conn.execute(
            """SELECT d.image_id, d.decision
               FROM current_decisions d
               JOIN images i ON i.id=d.image_id
               WHERE i.project_id=?""",
            (project_id,),
        ).fetchall()
        rows = conn.execute(
            "SELECT image_id, face_size_px, quality_json FROM faces ORDER BY image_id, id"
        ).fetchall()
        label_rows = conn.execute(
            """SELECT mi.image_id, mi.moment_id, l.label
               FROM moments m
               JOIN moment_images mi ON mi.moment_id=m.id
               LEFT JOIN moment_review_labels l
                 ON l.image_id=mi.image_id AND l.moment_id=mi.moment_id
               WHERE m.project_id=?""",
            (project_id,),
        ).fetchall()
        score_rows = conn.execute(
            """SELECT image_id, score_type, score, rank_in_scope, explanation_json
               FROM image_scores
               WHERE profile_id='general'
                 AND score_type IN ('overall', 'technical', 'aesthetic', 'subject')
               ORDER BY created_at DESC, id DESC"""
        ).fetchall()
        recommendation_rows = conn.execute(
            """SELECT r.image_id, r.recommended, r.reason_json
               FROM recommendations r
               JOIN images i ON i.id=r.image_id
               WHERE i.project_id=? AND r.profile_id='general'""",
            (project_id,),
        ).fetchall()
    review_by_image = {
        int(row["image_id"]): (int(row["moment_id"]), row["label"])
        for row in label_rows
    }
    decision_by_image = {
        int(row["image_id"]): str(row["decision"])
        for row in decision_rows
    }
    image_by_id = {int(row["id"]): dict(row) for row in image_rows}
    recommendation_by_image = {
        int(row["image_id"]): row for row in recommendation_rows
    }
    components_by_image: dict[int, dict[str, float]] = {}
    seen_components: set[tuple[int, str]] = set()
    overall_by_image: dict[int, tuple[float | None, int | None]] = {}
    overall_eligible_by_image: dict[int, bool] = {}
    missing_score_components_by_image: dict[int, list[str]] = {}
    seen_scores: set[tuple[int, str]] = set()
    for row in score_rows:
        image_id = int(row["image_id"])
        components = components_by_image.setdefault(image_id, {})
        score_type = str(row["score_type"])
        key = (image_id, score_type)
        explanation = _json_value(row["explanation_json"], {})
        if not isinstance(explanation, dict):
            explanation = {}
        current = explanation.get("scoring_revision") == CURRENT_SCORING_REVISION
        if key not in seen_scores:
            seen_scores.add(key)
            if score_type == "overall":
                overall_by_image[image_id] = (
                    float(row["score"])
                    if current and row["score"] is not None
                    else None,
                    int(row["rank_in_scope"])
                    if current and row["rank_in_scope"] is not None
                    else None,
                )
                overall_eligible_by_image[image_id] = (
                    current
                    and row["score"] is not None
                    and explanation.get("ranking_eligible") is True
                )
                missing = explanation.get("missing_weighted_components", [])
                missing_score_components_by_image[image_id] = (
                    [str(component) for component in missing]
                    if current and isinstance(missing, list)
                    else []
                )
        if (
            score_type in {"technical", "aesthetic", "subject"}
            and key not in seen_components
        ):
            seen_components.add(key)
            if current and row["score"] is not None:
                components[score_type] = float(row["score"])
    for row in rows:
        image_id = int(row["image_id"])
        quality = _json_value(row["quality_json"], {})
        if not isinstance(quality, dict):
            quality = {}
        aggregate = face_by_image.setdefault(
            image_id,
            {"count": 0, "largest_px": 0.0, "smiles": [], "emotion": "neutral_or_unknown", "closed": None, "gaze": None},
        )
        aggregate["count"] += 1
        aggregate["largest_px"] = max(float(aggregate["largest_px"]), float(row["face_size_px"] or 0.0))
        if quality.get("smile") is not None:
            aggregate["smiles"].append(float(quality["smile"]))
        if quality.get("emotion") == "smiling":
            aggregate["emotion"] = "smiling"
        if quality.get("blink") is not None:
            aggregate["closed"] = max(float(aggregate["closed"] or 0.0), float(quality["blink"]))
        if quality.get("gaze") is not None:
            aggregate["gaze"] = max(float(aggregate["gaze"] or 0.0), float(quality["gaze"]))

    enriched: list[list[dict[str, Any]]] = []
    for cluster in clusters:
        enriched_cluster = []
        for image in cluster:
            item = dict(image)
            overall = overall_by_image.get(int(image["id"]))
            item["s"] = overall[0] if overall is not None else None
            if overall is not None and overall[1] is not None:
                item["r"] = overall[1]
            source = image_by_id.get(int(image["id"]), {})
            moment_id, review_label = review_by_image.get(int(image["id"]), (None, None))
            face = face_by_image.get(int(image["id"]), {"count": 0, "largest_px": 0.0, "smiles": [], "emotion": "neutral_or_unknown", "closed": None, "gaze": None})
            image_id = int(image["id"])
            recommendation = recommendation_by_image.get(image_id)
            recommendation_reason = (
                _json_value(recommendation["reason_json"], {})
                if recommendation is not None
                else {}
            )
            if not isinstance(recommendation_reason, dict):
                recommendation_reason = {}
            ranking_eligible = overall_eligible_by_image.get(image_id, False)
            item.update(
                {
                    "file_name": source.get("file_name"),
                    "relative_path": source.get("relative_path"),
                    "moment_id": moment_id,
                    "decision": decision_by_image.get(int(image["id"])),
                    "review_label": review_label,
                    "faces": int(face["count"]),
                    "face_px": float(face["largest_px"]),
                    "smile": max(face["smiles"]) if face["smiles"] else None,
                    "emotion": face["emotion"],
                    "closed_eyes": face["closed"],
                    "gaze": face["gaze"],
                    "component_scores": components_by_image.get(int(image["id"]), {}),
                    "missing_score_components": missing_score_components_by_image.get(
                        image_id, []
                    ),
                    "a": (
                        int(recommendation["recommended"])
                        if recommendation is not None and ranking_eligible
                        else 0
                    ),
                    "recommendation_role": (
                        recommendation_reason.get("role")
                        if ranking_eligible
                        else None
                    ),
                    "recommendation_rank": (
                        recommendation_reason.get("rank")
                        if ranking_eligible
                        else None
                    ),
                    "album_recommended": (
                        bool(recommendation_reason.get("album_selected"))
                        if recommendation is not None and ranking_eligible
                        else False
                    ),
                }
            )
            enriched_cluster.append(item)
        enriched.append(enriched_cluster)
    return enriched


def get_compat_faces(db_path: str | Path, project_id: str, image_id: int) -> list[dict[str, Any]] | None:
    with create_connection(db_path) as conn:
        image = conn.execute(
            "SELECT 1 FROM images WHERE id=? AND project_id=?",
            (image_id, project_id),
        ).fetchone()
        if image is None:
            return None
        rows = conn.execute(
            "SELECT bbox_json, face_size_px, quality_json FROM faces WHERE image_id=? ORDER BY id",
            (image_id,),
        ).fetchall()

    result: list[dict[str, Any]] = []
    for row in rows:
        quality = _json_value(row["quality_json"], {})
        if not isinstance(quality, dict):
            quality = {}
        result.append(
            {
                "b": _json_value(row["bbox_json"], []),
                "px": row["face_size_px"] if row["face_size_px"] is not None else quality.get("px"),
                "pitch": quality.get("pitch"),
                "yaw": quality.get("yaw"),
                "sharp": quality.get("sharp"),
                "blink": quality.get("blink"),
                "smile": quality.get("smile"),
                "jaw": quality.get("jaw"),
                "gaze": quality.get("gaze"),
            }
        )
    return result


def get_image_media(db_path: str | Path, project_id: str, image_id: int) -> dict[str, Any] | None:
    with create_connection(db_path) as conn:
        image = conn.execute(
            "SELECT canonical_path, proxy_strategy FROM images WHERE id=? AND project_id=? AND file_state='present'",
            (image_id, project_id),
        ).fetchone()
        if image is None:
            return None
        derivatives = conn.execute(
            "SELECT derivative_type, relative_path, is_original FROM image_derivatives WHERE image_id=?",
            (image_id,),
        ).fetchall()
    return {
        "canonical_path": image["canonical_path"],
        "proxy_strategy": image["proxy_strategy"],
        "derivatives": {
            row["derivative_type"]: {
                "relative_path": row["relative_path"],
                "is_original": bool(row["is_original"]),
            }
            for row in derivatives
        },
    }


def apply_decision(
    db_path: str | Path,
    project_id: str,
    image_id: int,
    value: int | Literal["pick", "reject", "hold", "undecided"] | None,
) -> None:
    if value not in {None, 0, 1, "pick", "reject", "hold", "undecided"}:
        raise ValueError("decision must be pick, reject, hold, or undecided")
    decision = (
        "pick" if value in {1, "pick"}
        else "reject" if value in {0, "reject"}
        else "hold" if value == "hold"
        else None
    )
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    feedback_type = decision if decision is not None else "clear_decision"
    with create_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        image = conn.execute(
            "SELECT 1 FROM images WHERE id=? AND project_id=?",
            (image_id, project_id),
        ).fetchone()
        if image is None:
            raise LookupError(f"Image {image_id} was not found in this project")

        if decision is None:
            conn.execute("DELETE FROM current_decisions WHERE image_id=?", (image_id,))
        else:
            conn.execute(
                """
                INSERT INTO current_decisions(image_id, decision, source, updated_at)
                VALUES (?, ?, 'user', ?)
                ON CONFLICT(image_id) DO UPDATE SET
                    decision=excluded.decision, source='user', updated_at=excluded.updated_at
                """,
                (image_id, decision, now),
            )
        conn.execute(
            "INSERT INTO user_feedback(image_id, feedback_type, value_json, source, created_at) VALUES (?, ?, ?, 'user', ?)",
            (image_id, feedback_type, json.dumps(value), now),
        )
        conn.commit()


def get_project_status(db_path: str | Path, project_id: str) -> dict[str, Any] | None:
    with create_connection(db_path) as conn:
        project = conn.execute(
            "SELECT id, name, status FROM projects WHERE id=?",
            (project_id,),
        ).fetchone()
        if project is None:
            return None
        counts = conn.execute(
            "SELECT status, COUNT(*) AS count FROM jobs WHERE project_id=? GROUP BY status",
            (project_id,),
        ).fetchall()
    return {
        "project_id": project["id"],
        "name": project["name"],
        "status": project["status"],
        "jobs": {row["status"]: int(row["count"]) for row in counts},
    }


def get_job_status(db_path: str | Path, job_id: str) -> dict[str, Any] | None:
    with create_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT id, project_id, job_type, status, attempt_count, max_attempts,
                   progress_current, progress_total, skipped_count, failed_count,
                   error_text, created_at, started_at, completed_at, metadata_json
            FROM jobs WHERE id=?
            """,
            (job_id,),
        ).fetchone()
    if row is None:
        return None
    result = dict(row)
    result["metadata"] = _json_value(result.pop("metadata_json"), {})
    return result


def get_export_candidates(db_path: str | Path, project_id: str) -> list[dict[str, Any]]:
    with create_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT i.id, i.canonical_path, i.relative_path, i.file_name, i.folder_rel,
                   s.score, r.reason_json, d.decision,
                   CASE WHEN d.image_id IS NOT NULL THEN 'user' ELSE 'recommendation' END AS decision_source
            FROM images AS i
            LEFT JOIN current_decisions AS d ON d.image_id=i.id
            LEFT JOIN (
                SELECT image_id, recommended, reason_json,
                       ROW_NUMBER() OVER (
                           PARTITION BY image_id
                           ORDER BY CASE profile_id WHEN 'general' THEN 0 ELSE 1 END,
                                    created_at DESC
                       ) AS row_number
                FROM recommendations
            ) AS r ON r.image_id=i.id AND r.row_number=1
            LEFT JOIN (
                SELECT image_id, score,
                       ROW_NUMBER() OVER (
                           PARTITION BY image_id
                           ORDER BY CASE profile_id WHEN 'legacy' THEN 0 ELSE 1 END,
                                    created_at DESC, id DESC
                       ) AS row_number
                FROM image_scores WHERE profile_id IN ('legacy', 'general')
            ) AS s ON s.image_id=i.id AND s.row_number=1
            WHERE i.project_id=? AND i.file_state='present'
              AND CASE WHEN d.image_id IS NOT NULL THEN d.decision='pick'
                       ELSE COALESCE(r.recommended, 0)=1 END
            ORDER BY i.relative_path, i.id
            """,
            (project_id,),
        ).fetchall()
    candidates: list[dict[str, Any]] = []
    for row in rows:
        reason = _json_value(row["reason_json"], {})
        if isinstance(reason, dict):
            reason = reason.get("reason", reason.get("text", ""))
        candidates.append(
            {
                "id": int(row["id"]),
                "original_path": row["canonical_path"],
                "relative_path": row["relative_path"],
                "file_name": row["file_name"],
                "folder_rel": row["folder_rel"],
                "score": row["score"],
                "decision_source": row["decision_source"],
                "reason": str(reason or ("user pick" if row["decision"] == "pick" else "recommended")),
            }
        )
    return candidates


def _json_value(value: str | None, default: Any) -> Any:
    if not value:
        return default
    try:
        return json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return default


__all__ = [
    "apply_decision",
    "get_clusters",
    "get_v2_clusters",
    "get_compat_faces",
    "get_export_candidates",
    "get_image_media",
    "get_job_status",
    "get_project_status",
]