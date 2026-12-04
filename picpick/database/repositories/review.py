from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from picpick.database.connection import create_connection
from picpick.database.repositories.duplicate_runs import DuplicateRunRepository
from picpick.database.writer import get_writer
from picpick.ai.model_manager import ModelAssetManager
from picpick.scoring import CURRENT_SCORING_REVISION


def apply_moment_review_label(
    db_path: str | Path,
    project_id: str,
    moment_id: int,
    image_id: int,
    label: Literal["primary", "alternative"] | None,
) -> dict[str, Any]:
    if label not in {None, "primary", "alternative"}:
        raise ValueError("label must be primary, alternative, or null")

    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with create_connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        membership = conn.execute(
            """SELECT 1
               FROM moments m
               JOIN moment_images mi ON mi.moment_id=m.id
               JOIN images i ON i.id=mi.image_id
               WHERE m.id=? AND m.project_id=? AND i.id=? AND i.project_id=?""",
            (moment_id, project_id, image_id, project_id),
        ).fetchone()
        if membership is None:
            raise LookupError("Image is not a member of this moment in this project")

        current = conn.execute(
            "SELECT label FROM moment_review_labels WHERE image_id=?",
            (image_id,),
        ).fetchone()
        if current is None and label is None:
            labels = conn.execute(
                "SELECT image_id, label FROM moment_review_labels WHERE moment_id=? ORDER BY image_id",
                (moment_id,),
            ).fetchall()
            return {
                "moment_id": moment_id,
                "image_id": image_id,
                "label": None,
                "labels": [dict(row) for row in labels],
            }
        if current is not None and current["label"] == label:
            labels = conn.execute(
                "SELECT image_id, label FROM moment_review_labels WHERE moment_id=? ORDER BY image_id",
                (moment_id,),
            ).fetchall()
            return {
                "moment_id": moment_id,
                "image_id": image_id,
                "label": label,
                "labels": [dict(row) for row in labels],
            }

        if label == "primary":
            previous_primary = conn.execute(
                "SELECT image_id FROM moment_review_labels WHERE moment_id=? AND label='primary'",
                (moment_id,),
            ).fetchone()
            if previous_primary is not None and int(previous_primary["image_id"]) != image_id:
                previous_image_id = int(previous_primary["image_id"])
                conn.execute(
                    "UPDATE moment_review_labels SET label='alternative', updated_at=? WHERE image_id=?",
                    (now, previous_image_id),
                )
                conn.execute(
                    """INSERT INTO user_feedback(image_id, feedback_type, value_json, source, created_at)
                       VALUES (?, 'moment_review_label', ?, 'user', ?)""",
                    (
                        previous_image_id,
                        json.dumps(
                            {
                                "moment_id": moment_id,
                                "label": "alternative",
                                "reason": "primary_replaced",
                            }
                        ),
                        now,
                    ),
                )

        if label is None:
            conn.execute("DELETE FROM moment_review_labels WHERE image_id=?", (image_id,))
        else:
            conn.execute(
                """INSERT INTO moment_review_labels(image_id, moment_id, label, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(image_id) DO UPDATE SET
                       moment_id=excluded.moment_id,
                       label=excluded.label,
                       updated_at=excluded.updated_at""",
                (image_id, moment_id, label, now, now),
            )
            conn.execute("UPDATE moments SET user_locked=1 WHERE id=?", (moment_id,))

        conn.execute(
            """INSERT INTO user_feedback(image_id, feedback_type, value_json, source, created_at)
               VALUES (?, 'moment_review_label', ?, 'user', ?)""",
            (image_id, json.dumps({"moment_id": moment_id, "label": label}), now),
        )
        labels = conn.execute(
            "SELECT image_id, label FROM moment_review_labels WHERE moment_id=? ORDER BY image_id",
            (moment_id,),
        ).fetchall()
        conn.commit()
    return {
        "moment_id": moment_id,
        "image_id": image_id,
        "label": label,
        "labels": [dict(row) for row in labels],
    }


class ReviewRepository:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)

    def project_snapshot(self, project_id: str) -> dict[str, Any] | None:
        with create_connection(self.db_path) as conn:
            project = conn.execute(
                "SELECT id, name, root_path, cache_path, status, settings_json FROM projects WHERE id=?",
                (project_id,),
            ).fetchone()
            if project is None:
                return None
            counts = conn.execute(
                """SELECT
                    (SELECT COUNT(*) FROM images WHERE project_id=? AND file_state='present') AS images,
                    (SELECT COUNT(*) FROM current_decisions d JOIN images i ON i.id=d.image_id WHERE i.project_id=?) AS decisions,
                    (SELECT COUNT(*) FROM moments WHERE project_id=?) AS moments,
                    (SELECT COUNT(*) FROM image_groups WHERE project_id=? AND relation_type='exact_duplicate') AS exact_duplicates,
                    (SELECT COUNT(*) FROM image_groups WHERE project_id=? AND relation_type='near_duplicate') AS near_duplicates""",
                (project_id, project_id, project_id, project_id, project_id),
            ).fetchone()
            capture_time_row = conn.execute(
                """SELECT
                       COUNT(*) AS total,
                       SUM(CASE WHEN captured_at_source='exif' THEN 1 ELSE 0 END) AS exif,
                       SUM(CASE WHEN captured_at_source='exif' AND captured_at_timezone_known=1 THEN 1 ELSE 0 END) AS exif_timezone_known,
                       SUM(CASE WHEN captured_at_source='mtime' THEN 1 ELSE 0 END) AS mtime,
                       SUM(CASE WHEN captured_at_source='legacy_local' THEN 1 ELSE 0 END) AS legacy_local,
                       SUM(CASE WHEN captured_at_source IS NULL OR captured_at_source='unknown' THEN 1 ELSE 0 END) AS unknown,
                       MIN(CASE WHEN captured_at_source='mtime' THEN captured_at END) AS mtime_min,
                       MAX(CASE WHEN captured_at_source='mtime' THEN captured_at END) AS mtime_max
                   FROM images WHERE project_id=? AND file_state='present'""",
                (project_id,),
            ).fetchone()
            jobs = conn.execute(
                """SELECT id, job_type, status, progress_current, progress_total,
                          skipped_count, failed_count, attempt_count, max_attempts,
                          error_text, created_at, started_at, completed_at, updated_at, metadata_json
                   FROM jobs WHERE project_id=? ORDER BY created_at DESC LIMIT 20""",
                (project_id,),
            ).fetchall()
            folders = conn.execute(
                """SELECT folder_rel, sampled_count, median_long_side, formats_json,
                          has_exif_time_ratio, mtime_spread_seconds, detected_strategy,
                          user_override, warnings_json
                   FROM folder_profiles WHERE project_id=? ORDER BY folder_rel""",
                (project_id,),
            ).fetchall()
            errors = conn.execute(
                     """SELECT sf.canonical_path, sf.reason, sf.detail, sf.seen_at, i.id AS image_id
                         FROM skipped_files sf LEFT JOIN images i
                            ON i.project_id=sf.project_id AND i.canonical_path=sf.canonical_path
                         WHERE sf.project_id=? ORDER BY sf.seen_at DESC LIMIT 30""",
                (project_id,),
            ).fetchall()
            recent = conn.execute(
                """SELECT i.id, i.file_name, i.relative_path, i.captured_at, i.last_seen_at,
                          i.file_size AS original_bytes, i.width AS original_width,
                          i.height AS original_height, i.proxy_strategy,
                          i.proxy_strategy_reason,
                          (SELECT d.relative_path FROM image_derivatives d
                           WHERE d.image_id=i.id AND d.derivative_type='proxy'
                           ORDER BY d.created_at DESC, d.id DESC LIMIT 1) AS proxy_path,
                          (SELECT d.width FROM image_derivatives d
                           WHERE d.image_id=i.id AND d.derivative_type='proxy'
                           ORDER BY d.created_at DESC, d.id DESC LIMIT 1) AS proxy_width,
                          (SELECT d.height FROM image_derivatives d
                           WHERE d.image_id=i.id AND d.derivative_type='proxy'
                           ORDER BY d.created_at DESC, d.id DESC LIMIT 1) AS proxy_height,
                          (SELECT d.quality FROM image_derivatives d
                           WHERE d.image_id=i.id AND d.derivative_type='proxy'
                           ORDER BY d.created_at DESC, d.id DESC LIMIT 1) AS proxy_quality,
                          (SELECT d.source_fingerprint FROM image_derivatives d
                           WHERE d.image_id=i.id AND d.derivative_type='proxy'
                           ORDER BY d.created_at DESC, d.id DESC LIMIT 1) AS proxy_source_fingerprint,
                          COALESCE(
                            (SELECT d.source_fingerprint FROM image_derivatives d
                             WHERE d.image_id=i.id AND d.derivative_type='proxy'
                             ORDER BY d.created_at DESC, d.id DESC LIMIT 1),
                            (SELECT d.source_fingerprint FROM image_derivatives d
                             WHERE d.image_id=i.id AND d.derivative_type='thumb'
                             ORDER BY d.created_at DESC, d.id DESC LIMIT 1)
                          ) AS source_fingerprint,
                          (SELECT d.preprocessing_version FROM image_derivatives d
                           WHERE d.image_id=i.id AND d.derivative_type='proxy'
                           ORDER BY d.created_at DESC, d.id DESC LIMIT 1) AS proxy_preprocessing_version,
                          (SELECT d.relative_path FROM image_derivatives d
                           WHERE d.image_id=i.id AND d.derivative_type='thumb'
                           ORDER BY d.created_at DESC, d.id DESC LIMIT 1) AS thumbnail_path,
                          (SELECT d.width FROM image_derivatives d
                           WHERE d.image_id=i.id AND d.derivative_type='thumb'
                           ORDER BY d.created_at DESC, d.id DESC LIMIT 1) AS thumbnail_width,
                          (SELECT d.height FROM image_derivatives d
                           WHERE d.image_id=i.id AND d.derivative_type='thumb'
                           ORDER BY d.created_at DESC, d.id DESC LIMIT 1) AS thumbnail_height,
                          (SELECT d.quality FROM image_derivatives d
                           WHERE d.image_id=i.id AND d.derivative_type='thumb'
                           ORDER BY d.created_at DESC, d.id DESC LIMIT 1) AS thumbnail_quality
                   FROM images i WHERE i.project_id=? AND i.file_state='present'
                   ORDER BY i.last_seen_at DESC, i.id DESC LIMIT 12""",
                (project_id,),
            ).fetchall()
        settings = self._json_value(project["settings_json"], None)
        if not isinstance(settings, dict):
            raise ValueError(f"Project {project_id} has invalid settings_json")
        capture_time = dict(capture_time_row)
        total_capture_times = int(capture_time.pop("total") or 0)
        mtime_min = capture_time.pop("mtime_min")
        mtime_max = capture_time.pop("mtime_max")
        capture_time["total"] = total_capture_times
        capture_time["mtime_spread_seconds"] = (
            float(mtime_max) - float(mtime_min)
            if mtime_min is not None and mtime_max is not None
            else None
        )
        for key in ("exif", "exif_timezone_known", "mtime", "legacy_local", "unknown"):
            capture_time[key] = int(capture_time[key] or 0)
        duplicate_analysis = DuplicateRunRepository(self.db_path).latest(project_id)
        capture_time["exif_ratio"] = (
            capture_time["exif"] / total_capture_times if total_capture_times else None
        )
        warnings: list[str] = []
        if total_capture_times and capture_time["exif"] == 0 and capture_time["mtime"] == total_capture_times:
            warnings.append("capture_time_mtime_only")
        elif capture_time["exif"] and capture_time["mtime"]:
            warnings.append("capture_time_partially_fallback")
        if capture_time["unknown"]:
            warnings.append("capture_time_unknown")
        if capture_time["exif"] > capture_time["exif_timezone_known"]:
            warnings.append("exif_timezone_unknown")
        if capture_time["legacy_local"]:
            warnings.append("legacy_local_timestamps")
        if (
            capture_time["mtime"] > 1
            and capture_time["mtime_spread_seconds"] is not None
            and capture_time["mtime_spread_seconds"] < 30
        ):
            warnings.append("mtime_spread_under_30_seconds")
        capture_time["warnings"] = warnings
        return {
            "project_id": project["id"],
            "name": project["name"],
            "root_path": project["root_path"],
            "cache_path": project["cache_path"],
            "status": project["status"],
            "proxy_profile": str(settings.get("proxy_profile", "balanced")),
            "settings": settings,
            "totals": dict(counts),
            "capture_time": capture_time,
            "duplicate_analysis": duplicate_analysis,
            "recent_jobs": [self._job_dict(row) for row in jobs],
            "folders": [self._folder_dict(row) for row in folders],
            "errors": [dict(row) for row in errors],
            "recent_images": [dict(row) for row in recent],
            "model_assets": ModelAssetManager(project["cache_path"]).get_status(),
        }

    def image_why(self, project_id: str, image_id: int, profile_id: str = "general") -> dict[str, Any] | None:
        with create_connection(self.db_path) as conn:
            image = conn.execute(
                """SELECT id, file_name, relative_path, source_kind,
                          (SELECT mi.moment_id FROM moment_images mi
                           JOIN moments m ON m.id=mi.moment_id
                           WHERE mi.image_id=images.id AND m.project_id=images.project_id
                           ORDER BY mi.moment_id LIMIT 1) AS moment_id
                   FROM images WHERE project_id=? AND id=?""",
                (project_id, image_id),
            ).fetchone()
            if image is None:
                return None
            score = conn.execute(
                """SELECT score_type, score, confidence, scope_type, scope_id, rank_in_scope,
                          scope_size, components_json, flags_json, explanation_json, profile_id
                   FROM image_scores WHERE image_id=? AND profile_id=?
                   ORDER BY CASE score_type WHEN 'overall' THEN 0 ELSE 1 END,
                            created_at DESC, id DESC""",
                (image_id, profile_id),
            ).fetchall()
            if not score and profile_id != "legacy":
                score = conn.execute(
                    """SELECT score_type, score, confidence, scope_type, scope_id, rank_in_scope,
                              scope_size, components_json, flags_json, explanation_json, profile_id
                       FROM image_scores WHERE image_id=? AND profile_id='legacy'
                       ORDER BY CASE score_type WHEN 'overall' THEN 0 ELSE 1 END,
                                created_at DESC, id DESC""",
                    (image_id,),
                ).fetchall()
            decision = conn.execute(
                "SELECT decision, source FROM current_decisions WHERE image_id=?",
                (image_id,),
            ).fetchone()
            recommendation = conn.execute(
                "SELECT recommended, reason_json FROM recommendations WHERE image_id=? AND profile_id=?",
                (image_id, profile_id),
            ).fetchone()

            overall = next((row for row in score if row["score_type"] == "overall"), None)
            overall_explanation = (
                self._json_value(overall["explanation_json"], {})
                if overall is not None
                else {}
            )
            if not isinstance(overall_explanation, dict):
                overall_explanation = {}
            overall_current = (
                overall is not None
                and (
                    overall["profile_id"] == "legacy"
                    or overall_explanation.get("scoring_revision") == CURRENT_SCORING_REVISION
                )
            )
            overall_eligible = (
                overall_current
                and (
                    overall["profile_id"] == "legacy"
                    or overall_explanation.get("ranking_eligible") is True
                )
            )
            moment_id = int(image["moment_id"]) if image["moment_id"] is not None else None
            moment_rows = []
            if moment_id is not None:
                moment_rows = conn.execute(
                    """SELECT i.id, i.file_name, mi.position,
                             d.decision,
                             r.recommended, r.reason_json,
                             l.label AS review_label
                       FROM moment_images mi
                       JOIN moments m ON m.id=mi.moment_id
                       JOIN images i ON i.id=mi.image_id
                       LEFT JOIN current_decisions d ON d.image_id=i.id
                       LEFT JOIN recommendations r ON r.image_id=i.id AND r.profile_id=?
                       LEFT JOIN moment_review_labels l
                        ON l.image_id=i.id AND l.moment_id=mi.moment_id
                       WHERE mi.moment_id=? AND m.project_id=? AND i.file_state='present'
                       ORDER BY mi.position, i.id""",
                    (profile_id, moment_id, project_id),
                ).fetchall()
            moment_scores = []
            if moment_rows:
                moment_image_ids = [int(row["id"]) for row in moment_rows]
                placeholders = ",".join("?" for _ in moment_image_ids)
                moment_scores = conn.execute(
                    f"""SELECT image_id, profile_id, score_type, score, confidence, scope_type,
                              scope_id, rank_in_scope, components_json, flags_json,
                              explanation_json
                       FROM (
                           SELECT s.*,
                                  ROW_NUMBER() OVER (
                                      PARTITION BY s.image_id, s.score_type
                                      ORDER BY CASE WHEN s.profile_id=? THEN 0 ELSE 1 END,
                                      CASE
                                          WHEN s.scope_type='moment' AND s.scope_id=? THEN 0
                                          WHEN s.scope_type='image' AND s.scope_id=s.image_id THEN 1
                                          ELSE 2
                                      END, s.created_at DESC, s.id DESC
                                  ) AS row_number
                           FROM image_scores s
                           WHERE s.profile_id IN (?, 'legacy') AND s.image_id IN ({placeholders})
                       )
                       WHERE row_number=1""",
                    [profile_id, moment_id, profile_id, *moment_image_ids],
                ).fetchall()

        scores = []
        for row in score:
            explanation = self._json_value(row["explanation_json"], {})
            if not isinstance(explanation, dict):
                explanation = {}
            current = (
                row["profile_id"] == "legacy"
                or explanation.get("scoring_revision") == CURRENT_SCORING_REVISION
            )
            if not current:
                explanation = {
                    **explanation,
                    "available": False,
                    "ranking_eligible": False,
                    "stale": True,
                }
            scores.append(
                {
                    "score_type": row["score_type"],
                    "score": row["score"] if current else None,
                    "confidence": row["confidence"] if current else None,
                    "scope_type": row["scope_type"],
                    "scope_id": row["scope_id"],
                    "rank_in_scope": row["rank_in_scope"] if current else None,
                    "scope_size": row["scope_size"] if current else None,
                    "components": self._json_value(row["components_json"], {}) if current else {},
                    "flags": self._json_value(row["flags_json"], []),
                    "explanation": explanation,
                }
            )
        moment_score_by_image: dict[int, dict[str, dict[str, Any]]] = {}
        for row in moment_scores:
            explanation = self._json_value(row["explanation_json"], {})
            if not isinstance(explanation, dict):
                explanation = {}
            current = (
                row["profile_id"] == "legacy"
                or explanation.get("scoring_revision") == CURRENT_SCORING_REVISION
            )
            ranking_eligible = (
                current
                and (
                    row["profile_id"] == "legacy"
                    or explanation.get("ranking_eligible") is True
                )
            )
            moment_score_by_image.setdefault(int(row["image_id"]), {})[str(row["score_type"])] = {
                "profile_id": row["profile_id"],
                "score": row["score"] if current else None,
                "confidence": row["confidence"] if current else None,
                "scope_type": row["scope_type"],
                "rank_in_scope": row["rank_in_scope"] if current else None,
                "components": self._json_value(row["components_json"], {}) if current else {},
                "flags": self._json_value(row["flags_json"], []),
                "explanation": explanation,
                "ranking_eligible": ranking_eligible,
            }
        moment_comparison: list[dict[str, Any]] = []
        overall_values = {
            image_id: (
                component_scores.get("overall", {}).get("score")
                if component_scores.get("overall", {}).get("ranking_eligible") is True
                else None
            )
            for image_id, component_scores in moment_score_by_image.items()
        }
        best = None
        if overall_eligible and overall is not None and overall["scope_type"] == "moment":
            eligible_scores = [
                (candidate_id, value)
                for candidate_id, value in overall_values.items()
                if value is not None
            ]
            if eligible_scores:
                best_image_id, best_value = max(eligible_scores, key=lambda item: float(item[1]))
                best = {"image_id": best_image_id, "score": best_value}
        ranked_ids = sorted(
            (
                int(row["id"])
                for row in moment_rows
                if overall_values.get(int(row["id"])) is not None
            ),
            key=lambda candidate_id: (
                -float(overall_values[candidate_id]),
                next(int(row["position"]) for row in moment_rows if int(row["id"]) == candidate_id),
                candidate_id,
            ),
        )
        comparison_rank = {candidate_id: rank for rank, candidate_id in enumerate(ranked_ids, start=1)}
        best_score = next(
            (overall_values[candidate_id] for candidate_id in ranked_ids),
            None,
        )
        for row in moment_rows:
            candidate_id = int(row["id"])
            candidate_scores = moment_score_by_image.get(candidate_id, {})
            overall_score = candidate_scores.get("overall", {}).get("score")
            overall_components = candidate_scores.get("overall", {}).get("components", {})
            strengths = sorted(
                (
                    (str(name), float(value))
                    for name, value in overall_components.items()
                    if isinstance(value, (int, float))
                ),
                key=lambda item: item[1],
                reverse=True,
            )
            reason = (
                f"Highest available overall score in this moment ({overall_score:.3f})."
                if overall_score is not None and overall_score == best_score
                else (
                    f"Ranked #{comparison_rank[candidate_id]} of {len(ranked_ids)} by available overall score."
                    if overall_score is not None
                    else "No overall score is available for this image."
                )
            )
            candidate_rankable = (
                candidate_scores.get("overall", {}).get("ranking_eligible") is True
            )
            recommendation_reason = (
                self._json_value(row["reason_json"], {}) if candidate_rankable else {}
            )
            moment_comparison.append(
                {
                    "image_id": candidate_id,
                    "file_name": row["file_name"],
                    "position": int(row["position"]),
                    "rank": comparison_rank.get(candidate_id),
                    "overall_score": overall_score,
                    "score_delta_to_best": (
                        float(best_score) - float(overall_score)
                        if best_score is not None and overall_score is not None
                        else None
                    ),
                    "scores": candidate_scores,
                    "strongest_contributions": [name for name, _ in strengths[:3]],
                    "ranking_reason": reason,
                    "decision": row["decision"],
                    "recommended": (
                        bool(row["recommended"])
                        if candidate_rankable and row["recommended"] is not None
                        else None
                    ),
                    "recommendation_reason": recommendation_reason,
                    "review_label": row["review_label"],
                }
            )
        explanation = overall_explanation
        if overall is not None and not overall_current:
            explanation = {
                **overall_explanation,
                "available": False,
                "ranking_eligible": False,
                "stale": True,
            }
        return {
            "image_id": int(image["id"]),
            "file_name": image["file_name"],
            "relative_path": image["relative_path"],
            "source_kind": image["source_kind"],
            "profile_id": overall["profile_id"] if overall is not None else profile_id,
            "score": overall["score"] if overall_current else None,
            "rank_in_moment": overall["rank_in_scope"] if overall_eligible else None,
            "moment_size": overall["scope_size"] if overall_eligible else None,
            "moment_id": moment_id,
            "components": (
                self._json_value(overall["components_json"], {})
                if overall_current
                else {}
            ),
            "flags": self._json_value(overall["flags_json"], []) if overall is not None else [],
            "explanation": explanation,
            "scores": scores,
            "comparison_to_best": dict(best) if best is not None else None,
            "moment_comparison": moment_comparison,
            "decision": decision["decision"] if decision is not None else None,
            "decision_source": decision["source"] if decision is not None else ("recommendation" if recommendation is not None and overall_eligible else "undecided"),
            "recommended": (
                bool(recommendation["recommended"])
                if recommendation is not None and overall_eligible
                else None
            ),
        }

    def set_folder_override(
        self,
        project_id: str,
        folder_rel: str,
        strategy: str,
        *,
        max_original_dimension: int = 2560,
    ) -> None:
        if strategy not in {"use_as_is", "generate_proxy"}:
            raise ValueError("strategy must be use_as_is or generate_proxy")
        if max_original_dimension <= 0:
            raise ValueError("max_original_dimension must be positive")
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        size_reason = f"long_side_exceeds_{max_original_dimension}_px"

        def update() -> None:
            with create_connection(self.db_path) as conn:
                cursor = conn.execute(
                    "UPDATE folder_profiles SET user_override=?, probed_at=? WHERE project_id=? AND folder_rel=?",
                    (strategy, now, project_id, folder_rel),
                )
                if cursor.rowcount == 0:
                    raise KeyError(folder_rel)
                conn.execute(
                    """UPDATE images SET
                           proxy_strategy=CASE
                               WHEN MAX(COALESCE(width, 0), COALESCE(height, 0))>? OR COALESCE(orientation, 1)!=1
                                   THEN 'generate_proxy'
                               ELSE ? END,
                           proxy_strategy_reason=CASE
                               WHEN MAX(COALESCE(width, 0), COALESCE(height, 0))>? THEN ?
                               WHEN COALESCE(orientation, 1)!=1 THEN 'orientation_requires_normalization'
                               WHEN ?='generate_proxy' THEN 'folder_override_generate_proxy'
                               ELSE 'folder_override_use_as_is' END
                       WHERE project_id=? AND folder_rel=?""",
                    (
                        max_original_dimension,
                        strategy,
                        max_original_dimension,
                        size_reason,
                        strategy,
                        project_id,
                        folder_rel,
                    ),
                )
                conn.commit()

        get_writer(self.db_path).submit(update).result()

    def get_proxy_profile(self, project_id: str) -> str:
        with create_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT settings_json FROM projects WHERE id=?",
                (project_id,),
            ).fetchone()
        if row is None:
            raise KeyError(project_id)
        settings = self._json_value(row["settings_json"], None)
        if not isinstance(settings, dict):
            raise ValueError(f"Project {project_id} has invalid settings_json")
        return str(settings.get("proxy_profile", "balanced"))

    def get_project_settings(self, project_id: str) -> dict[str, Any]:
        with create_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT settings_json FROM projects WHERE id=?",
                (project_id,),
            ).fetchone()
        if row is None:
            raise KeyError(project_id)
        settings = self._json_value(row["settings_json"], None)
        if not isinstance(settings, dict):
            raise ValueError(f"Project {project_id} has invalid settings_json")
        return settings

    def set_face_settings(self, project_id: str, face_settings: dict[str, bool]) -> dict[str, Any]:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        def update() -> dict[str, Any]:
            with create_connection(self.db_path) as conn:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT settings_json FROM projects WHERE id=?",
                    (project_id,),
                ).fetchone()
                if row is None:
                    raise KeyError(project_id)
                settings = self._json_value(row["settings_json"], None)
                if not isinstance(settings, dict):
                    raise ValueError(f"Project {project_id} has invalid settings_json")
                settings.update(face_settings)
                if not face_settings["face_identity_enabled"]:
                    settings.pop("face_identity_grouping", None)
                conn.execute(
                    "UPDATE projects SET settings_json=?, updated_at=? WHERE id=?",
                    (json.dumps(settings, ensure_ascii=False), now, project_id),
                )
                if not face_settings["face_identity_enabled"]:
                    conn.execute(
                        "DELETE FROM face_identity_pair_reviews WHERE project_id=?",
                        (project_id,),
                    )
                    conn.execute(
                        "DELETE FROM face_identity_group_merge_overrides WHERE project_id=?",
                        (project_id,),
                    )
                    conn.execute(
                        "DELETE FROM face_identity_group_merge_backups WHERE project_id=?",
                        (project_id,),
                    )
                    conn.execute(
                        "DELETE FROM face_identity_group_merge_reviews WHERE project_id=?",
                        (project_id,),
                    )
                    conn.execute(
                        """UPDATE faces SET embedding=NULL, embedding_model_id=NULL,
                                  embedding_dimension=NULL, embedding_dtype=NULL,
                                  embedding_preprocessing_version=NULL
                           WHERE image_id IN (SELECT id FROM images WHERE project_id=?)""",
                        (project_id,),
                    )
                    conn.execute(
                        """DELETE FROM face_people
                           WHERE assignment_source='model' AND user_confirmed=0
                             AND person_id IN (SELECT id FROM people WHERE project_id=?)""",
                        (project_id,),
                    )
                    conn.execute(
                        """DELETE FROM people
                           WHERE project_id=? AND user_confirmed=0
                             AND NOT EXISTS (
                                 SELECT 1 FROM face_people fp WHERE fp.person_id=people.id
                             )""",
                        (project_id,),
                    )
                conn.commit()
                return settings

        return get_writer(self.db_path).submit(update).result()

    def set_face_identity_grouping(
        self,
        project_id: str,
        *,
        similarity_threshold: float,
        model_id: str,
        preprocessing_version: str,
    ) -> dict[str, Any]:
        if (
            not math.isfinite(similarity_threshold)
            or not -1.0 <= similarity_threshold <= 1.0
        ):
            raise ValueError("Face identity similarity threshold must be between -1 and 1")
        if not model_id or not preprocessing_version:
            raise ValueError("Face identity grouping requires model and preprocessing provenance")
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        def update() -> dict[str, Any]:
            with create_connection(self.db_path) as conn:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT settings_json FROM projects WHERE id=?",
                    (project_id,),
                ).fetchone()
                if row is None:
                    raise KeyError(project_id)
                settings = self._json_value(row["settings_json"], None)
                if not isinstance(settings, dict):
                    raise ValueError(f"Project {project_id} has invalid settings_json")
                if not settings.get("face_identity_enabled", False):
                    raise PermissionError("Face identity matching is disabled for this project")
                settings["face_identity_grouping"] = {
                    "similarity_threshold": similarity_threshold,
                    "model_id": model_id,
                    "preprocessing_version": preprocessing_version,
                    "method": "complete_link",
                    "source": "pair_review",
                }
                conn.execute(
                    "UPDATE projects SET settings_json=?, updated_at=? WHERE id=?",
                    (json.dumps(settings, ensure_ascii=False), now, project_id),
                )
                conn.commit()
                return settings

        return get_writer(self.db_path).submit(update).result()

    def set_proxy_profile(self, project_id: str, profile: str) -> None:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        def update() -> None:
            with create_connection(self.db_path) as conn:
                row = conn.execute(
                    "SELECT settings_json FROM projects WHERE id=?",
                    (project_id,),
                ).fetchone()
                if row is None:
                    raise KeyError(project_id)
                settings = self._json_value(row["settings_json"], None)
                if not isinstance(settings, dict):
                    raise ValueError(f"Project {project_id} has invalid settings_json")
                settings["proxy_profile"] = profile
                conn.execute(
                    "UPDATE projects SET settings_json=?, updated_at=? WHERE id=?",
                    (json.dumps(settings, ensure_ascii=False), now, project_id),
                )
                conn.commit()

        get_writer(self.db_path).submit(update).result()

    @staticmethod
    def _json_value(value: str | None, default: Any) -> Any:
        if not value:
            return default
        try:
            return json.loads(value)
        except (TypeError, json.JSONDecodeError):
            return default

    @classmethod
    def _job_dict(cls, row: Any) -> dict[str, Any]:
        result = dict(row)
        result["metadata"] = cls._json_value(result.pop("metadata_json"), {})
        return result

    @classmethod
    def _folder_dict(cls, row: Any) -> dict[str, Any]:
        result = dict(row)
        result["formats"] = cls._json_value(result.pop("formats_json"), {})
        result["warnings"] = cls._json_value(result.pop("warnings_json"), [])
        return result


__all__ = ["ReviewRepository"]