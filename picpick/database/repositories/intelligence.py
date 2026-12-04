from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import math
import json
import struct
from typing import Any, Mapping, Sequence

from picpick.database.connection import create_connection
from picpick.database.writer import get_writer
from picpick.scoring import CURRENT_SCORING_REVISION


class IntelligenceRepository:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)

    def _write(self, operation):
        def execute() -> Any:
            with create_connection(self.db_path) as conn:
                result = operation(conn)
                conn.commit()
                return result

        return get_writer(self.db_path).submit(execute).result()

    def list_project_images(self, project_id: str) -> list[dict[str, Any]]:
        with create_connection(self.db_path) as conn:
            rows = conn.execute(
                """SELECT id, project_id, canonical_path, relative_path, file_size, captured_at,
                          captured_at_source, captured_at_timezone_known, perceptual_hash, file_state, proxy_strategy,
                          (SELECT relative_path FROM image_derivatives d
                           WHERE d.image_id=images.id AND d.derivative_type='proxy'
                           ORDER BY d.created_at DESC, d.id DESC LIMIT 1) AS proxy_relative_path
                   FROM images WHERE project_id=? AND file_state!='missing' ORDER BY captured_at, id""",
                (project_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_project_for_image(self, image_id: int) -> str | None:
        with create_connection(self.db_path) as conn:
            row = conn.execute("SELECT project_id FROM images WHERE id=?", (image_id,)).fetchone()
        return str(row[0]) if row is not None else None

    def get_project_settings(self, image_ids: Sequence[int]) -> dict[str, Any]:
        if not image_ids:
            return {}
        placeholders = ",".join("?" for _ in image_ids)
        with create_connection(self.db_path) as conn:
            row = conn.execute(
                f"""SELECT p.settings_json
                    FROM projects p JOIN images i ON i.project_id=p.id
                    WHERE i.id IN ({placeholders}) LIMIT 1""",
                list(image_ids),
            ).fetchone()
        if row is None:
            return {}
        settings = json.loads(row["settings_json"] or "{}")
        if not isinstance(settings, dict):
            raise ValueError("Project settings must be a JSON object")
        return settings

    def has_complete_face_analysis(self, image_ids: Sequence[int]) -> bool:
        if not image_ids:
            return False
        placeholders = ",".join("?" for _ in image_ids)
        with create_connection(self.db_path) as conn:
            image = conn.execute(
                f"SELECT project_id FROM images WHERE id IN ({placeholders}) LIMIT 1",
                list(image_ids),
            ).fetchone()
            if image is None:
                return False
            project_id = str(image["project_id"])
            expected_count = int(
                conn.execute(
                    """SELECT COUNT(*) FROM images
                       WHERE project_id=? AND file_state!='missing'""",
                    (project_id,),
                ).fetchone()[0]
            )
            job = conn.execute(
                """SELECT status, progress_current, progress_total,
                          skipped_count, failed_count
                   FROM jobs
                   WHERE project_id=? AND job_type='faces'
                   ORDER BY created_at DESC, id DESC
                   LIMIT 1""",
                (project_id,),
            ).fetchone()
        return bool(
            job is not None
            and job["status"] == "succeeded"
            and int(job["progress_current"]) == expected_count
            and job["progress_total"] is not None
            and int(job["progress_total"]) == expected_count
            and int(job["skipped_count"]) == 0
            and int(job["failed_count"]) == 0
        )

    def update_content_hash(self, image_id: int, digest: str) -> None:
        self._write(lambda conn: conn.execute("UPDATE images SET content_sha256=? WHERE id=?", (digest, image_id)))

    def ensure_model_registered(self, manifest: Mapping[str, Any], *, local_path: str | Path) -> None:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        requested_state = str(manifest.get("install_state", ""))
        install_state = (
            requested_state
            if requested_state in {"verified", "downloaded_verified", "downloaded_unverified"}
            else "cached_unverified"
        )

        self._write(
            lambda conn: conn.execute(
                """INSERT OR IGNORE INTO model_registry(
                       id, display_name, version, model_kind, source_uri, local_path,
                       checksum_sha256, license_id, license_url, commercial_use_status,
                       install_policy, install_state, runtime, device_requirements_json,
                       input_spec_json, output_spec_json, enabled, created_at, updated_at
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    manifest["id"],
                    manifest["display_name"],
                    manifest["version"],
                    manifest["model_kind"],
                    manifest.get("source_uri"),
                    str(local_path),
                    manifest.get("checksum_sha256"),
                    manifest.get("license_id"),
                    manifest.get("license_url"),
                    manifest.get("commercial_use_status", "unverified"),
                    manifest["install_policy"],
                    install_state,
                    str(manifest.get("runtime", "open_clip")),
                    json.dumps(manifest.get("device_requirements_json", {}), sort_keys=True),
                    json.dumps(manifest.get("input_spec_json", {}), sort_keys=True),
                    json.dumps(manifest.get("output_spec_json", {}), sort_keys=True),
                    int(bool(manifest.get("enabled", True))),
                    now,
                    now,
                ),
            )
        )

    def replace_face_detections(
        self,
        project_id: str,
        detections: Mapping[int, Sequence[Mapping[str, Any]]],
        *,
        detector_model_id: str = "opencv_haar_face",
        require_identity_opt_in: bool = False,
    ) -> int:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        def replace(conn) -> int:
            if require_identity_opt_in:
                project = conn.execute(
                    "SELECT settings_json FROM projects WHERE id=?",
                    (project_id,),
                ).fetchone()
                if project is None:
                    raise KeyError(project_id)
                settings = json.loads(project["settings_json"] or "{}")
                if not isinstance(settings, dict):
                    raise ValueError(f"Project {project_id} has invalid settings_json")
                if not settings.get("face_identity_enabled", False):
                    raise PermissionError("Face identity matching was disabled before results could be saved")
            image_ids = [
                int(row[0])
                for row in conn.execute(
                    "SELECT id FROM images WHERE project_id=?",
                    (project_id,),
                ).fetchall()
            ]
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
            if image_ids:
                placeholders = ",".join("?" for _ in image_ids)
                conn.execute(f"DELETE FROM faces WHERE image_id IN ({placeholders})", image_ids)
            conn.execute(
                """DELETE FROM people
                   WHERE project_id=? AND user_confirmed=0
                     AND NOT EXISTS (
                         SELECT 1 FROM face_people fp WHERE fp.person_id=people.id
                     )""",
                (project_id,),
            )

            inserted = 0
            for image_id in image_ids:
                for face in detections.get(image_id, []):
                    embedding_values = face.get("embedding")
                    embedding_model_id = face.get("identity_model_id")
                    preprocessing_version = face.get("embedding_preprocessing_version")
                    embedding_blob: bytes | None = None
                    embedding_dimension: int | None = None
                    embedding_dtype: str | None = None
                    if embedding_values is not None:
                        if not isinstance(embedding_model_id, str) or not embedding_model_id:
                            raise ValueError("Face embedding is missing its model id")
                        if not isinstance(preprocessing_version, str) or not preprocessing_version:
                            raise ValueError("Face embedding is missing its preprocessing version")
                        values = [float(value) for value in embedding_values]
                        if not values or any(not math.isfinite(value) for value in values):
                            raise ValueError("Face embeddings must contain finite values")
                        embedding_blob = struct.pack(f"<{len(values)}f", *values)
                        embedding_dimension = len(values)
                        embedding_dtype = "float32"
                    elif embedding_model_id is not None or preprocessing_version is not None:
                        raise ValueError("Face embedding metadata cannot be stored without an embedding")
                    quality_json = {key: value for key, value in face.items() if key != "embedding"}
                    conn.execute(
                        """INSERT INTO faces(
                            image_id, detector_model_id, bbox_json, face_size_px,
                            detection_confidence, quality_json, embedding_model_id, embedding,
                            embedding_dimension, embedding_dtype, embedding_preprocessing_version, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            image_id,
                            detector_model_id,
                            json.dumps(face.get("b", []), sort_keys=True),
                            face.get("px"),
                            face.get("detection_confidence"),
                            json.dumps(quality_json, sort_keys=True),
                            embedding_model_id,
                            embedding_blob,
                            embedding_dimension,
                            embedding_dtype,
                            preprocessing_version,
                            now,
                        ),
                    )
                    inserted += 1
            return inserted

        return self._write(replace)

    def list_face_embeddings(self, project_id: str, *, model_id: str) -> list[tuple[int, list[float]]]:
        return [
            (face_id, vector)
            for face_id, _image_id, vector in self.list_face_embeddings_with_image_ids(
                project_id,
                model_id=model_id,
            )
        ]

    def list_face_embeddings_with_image_ids(
        self,
        project_id: str,
        *,
        model_id: str,
    ) -> list[tuple[int, int, list[float]]]:
        with create_connection(self.db_path) as conn:
            rows = conn.execute(
                """SELECT f.id, i.id AS image_id, f.embedding, f.embedding_dimension, f.embedding_dtype,
                          f.embedding_model_id, f.embedding_preprocessing_version
                   FROM faces f JOIN images i ON i.id=f.image_id
                   WHERE i.project_id=? AND i.file_state!='missing'
                     AND f.embedding IS NOT NULL AND f.embedding_model_id=?
                   ORDER BY f.id""",
                (project_id, model_id),
            ).fetchall()
        vectors: list[tuple[int, int, list[float]]] = []
        for row in rows:
            dimension = row["embedding_dimension"]
            dtype = row["embedding_dtype"]
            payload = bytes(row["embedding"])
            if not isinstance(dimension, int) or dimension <= 0:
                raise ValueError(f"Face {row['id']} has invalid embedding dimension metadata")
            if dtype != "float32":
                raise ValueError(f"Face {row['id']} has unsupported embedding dtype: {dtype}")
            if row["embedding_model_id"] != model_id:
                raise ValueError(f"Face {row['id']} embedding model does not match the query")
            if not row["embedding_preprocessing_version"]:
                raise ValueError(f"Face {row['id']} is missing its preprocessing version")
            if len(payload) != dimension * 4:
                raise ValueError(f"Face {row['id']} embedding blob length does not match its dimension")
            values = list(struct.unpack(f"<{dimension}f", payload))
            if any(not math.isfinite(value) for value in values):
                raise ValueError(f"Face {row['id']} embedding contains non-finite values")
            vectors.append((int(row["id"]), int(row["image_id"]), values))
        return vectors

    def list_face_identity_model_groups(
        self,
        project_id: str,
        *,
        model_id: str,
    ) -> list[dict[str, Any]]:
        embeddings = {
            face_id: (image_id, vector)
            for face_id, image_id, vector in self.list_face_embeddings_with_image_ids(
                project_id,
                model_id=model_id,
            )
        }
        with create_connection(self.db_path) as conn:
            rows = conn.execute(
                """SELECT p.id AS group_id, f.id AS face_id, i.id AS image_id,
                          f.bbox_json
                   FROM people p
                   JOIN face_people fp ON fp.person_id=p.id
                   JOIN faces f ON f.id=fp.face_id
                   JOIN images i ON i.id=f.image_id
                   WHERE p.project_id=? AND p.user_confirmed=0
                     AND fp.assignment_source='model' AND fp.user_confirmed=0
                     AND i.file_state!='missing'
                   ORDER BY p.id, f.id""",
                (project_id,),
            ).fetchall()
        groups_by_id: dict[int, dict[str, Any]] = {}
        for row in rows:
            group_id = int(row["group_id"])
            face_id = int(row["face_id"])
            embedding = embeddings.get(face_id)
            if embedding is None or embedding[0] != int(row["image_id"]):
                raise ValueError(
                    f"Model face group {group_id} contains face {face_id} without a current embedding"
                )
            bbox = json.loads(row["bbox_json"])
            if (
                not isinstance(bbox, list)
                or len(bbox) != 4
                or any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in bbox)
            ):
                raise ValueError(f"Face {face_id} has an invalid bounding box")
            group = groups_by_id.setdefault(
                group_id,
                {"group_id": group_id, "faces": []},
            )
            group["faces"].append(
                {
                    "face_id": face_id,
                    "image_id": int(row["image_id"]),
                    "bbox": [float(value) for value in bbox],
                    "embedding": embedding[1],
                }
            )
        return list(groups_by_id.values())

    def face_identity_group_merge_state(self, project_id: str) -> dict[str, Any]:
        with create_connection(self.db_path) as conn:
            backup = conn.execute(
                """SELECT model_id, preprocessing_version, grouping_was_present,
                          grouping_json, groups_json, created_at
                   FROM face_identity_group_merge_backups WHERE project_id=?""",
                (project_id,),
            ).fetchone()
            rows = conn.execute(
                """SELECT model_id, preprocessing_version, face_ids_json
                   FROM face_identity_group_merge_overrides
                   WHERE project_id=? ORDER BY id""",
                (project_id,),
            ).fetchall()
            review_rows = conn.execute(
                """SELECT model_id, preprocessing_version, left_group_signature,
                          right_group_signature, decision, similarity
                   FROM face_identity_group_merge_reviews
                   WHERE project_id=?""",
                (project_id,),
            ).fetchall()
        backup_data = None
        if backup is not None:
            groups = json.loads(backup["groups_json"])
            if not isinstance(groups, list) or any(
                not isinstance(group, list)
                or any(type(face_id) is not int or face_id <= 0 for face_id in group)
                for group in groups
            ):
                raise ValueError(f"Project {project_id} has invalid face-group backup data")
            backup_data = {
                "model_id": str(backup["model_id"]),
                "preprocessing_version": str(backup["preprocessing_version"]),
                "grouping_was_present": bool(backup["grouping_was_present"]),
                "grouping_json": backup["grouping_json"],
                "groups": groups,
                "created_at": str(backup["created_at"]),
            }
        overrides: list[dict[str, Any]] = []
        for row in rows:
            face_ids = json.loads(row["face_ids_json"])
            if (
                not isinstance(face_ids, list)
                or len(face_ids) < 2
                or any(type(face_id) is not int or face_id <= 0 for face_id in face_ids)
                or len(set(face_ids)) != len(face_ids)
            ):
                raise ValueError(f"Project {project_id} has invalid face-group merge data")
            overrides.append(
                {
                    "model_id": str(row["model_id"]),
                    "preprocessing_version": str(row["preprocessing_version"]),
                    "face_ids": face_ids,
                }
            )
        reviews = [
            {
                "model_id": str(row["model_id"]),
                "preprocessing_version": str(row["preprocessing_version"]),
                "left_group_signature": str(row["left_group_signature"]),
                "right_group_signature": str(row["right_group_signature"]),
                "decision": str(row["decision"]),
                "similarity": float(row["similarity"]),
            }
            for row in review_rows
        ]
        return {"backup": backup_data, "overrides": overrides, "reviews": reviews}

    def record_face_identity_group_merge_review(
        self,
        project_id: str,
        *,
        model_id: str,
        preprocessing_version: str,
        left_group_signature: str,
        right_group_signature: str,
        decision: str,
        similarity: float,
    ) -> None:
        if decision not in {"merge", "separate"}:
            raise ValueError("Face-group merge review decision must be merge or separate")
        if not left_group_signature or not right_group_signature:
            raise ValueError("Face-group merge review signatures are required")
        if left_group_signature == right_group_signature:
            raise ValueError("A face group cannot be reviewed against itself")
        if not math.isfinite(similarity) or not -1.0 <= similarity <= 1.0:
            raise ValueError("Face-group merge similarity must be between -1 and 1")
        left_group_signature, right_group_signature = sorted(
            (left_group_signature, right_group_signature)
        )
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        def save(conn) -> None:
            conn.execute(
                """INSERT INTO face_identity_group_merge_reviews(
                       project_id, model_id, preprocessing_version,
                       left_group_signature, right_group_signature, decision,
                       similarity, created_at, updated_at
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(
                       project_id, model_id, preprocessing_version,
                       left_group_signature, right_group_signature
                   ) DO UPDATE SET decision=excluded.decision,
                                   similarity=excluded.similarity,
                                   updated_at=excluded.updated_at""",
                (
                    project_id,
                    model_id,
                    preprocessing_version,
                    left_group_signature,
                    right_group_signature,
                    decision,
                    similarity,
                    now,
                    now,
                ),
            )

        self._write(save)

    def list_face_embedding_preprocessing_versions(
        self,
        project_id: str,
        *,
        model_id: str,
    ) -> list[str]:
        with create_connection(self.db_path) as conn:
            rows = conn.execute(
                """SELECT DISTINCT f.embedding_preprocessing_version
                   FROM faces f JOIN images i ON i.id=f.image_id
                   WHERE i.project_id=? AND i.file_state!='missing'
                     AND f.embedding IS NOT NULL AND f.embedding_model_id=?
                   ORDER BY f.embedding_preprocessing_version""",
                (project_id, model_id),
            ).fetchall()
        return [str(row[0]) for row in rows if row[0]]

    def list_face_identity_review_candidates(
        self,
        project_id: str,
        *,
        model_id: str,
    ) -> list[dict[str, Any]]:
        with create_connection(self.db_path) as conn:
            rows = conn.execute(
                """SELECT f.id, f.image_id, f.bbox_json, f.embedding, f.embedding_dimension,
                          f.embedding_dtype, f.embedding_model_id, f.embedding_preprocessing_version
                   FROM faces f JOIN images i ON i.id=f.image_id
                   WHERE i.project_id=? AND i.file_state!='missing'
                     AND f.embedding IS NOT NULL AND f.embedding_model_id=?
                   ORDER BY f.id""",
                (project_id, model_id),
            ).fetchall()
        candidates: list[dict[str, Any]] = []
        for row in rows:
            dimension = row["embedding_dimension"]
            payload = row["embedding"]
            if not isinstance(dimension, int) or dimension <= 0 or not isinstance(payload, bytes):
                raise ValueError(f"Face {row['id']} has invalid embedding metadata")
            if row["embedding_dtype"] != "float32":
                raise ValueError(f"Face {row['id']} has unsupported embedding dtype")
            if not row["embedding_preprocessing_version"]:
                raise ValueError(f"Face {row['id']} is missing its preprocessing version")
            if len(payload) != dimension * 4:
                raise ValueError(f"Face {row['id']} embedding blob length does not match its dimension")
            values = list(struct.unpack(f"<{dimension}f", payload))
            if any(not math.isfinite(value) for value in values):
                raise ValueError(f"Face {row['id']} embedding contains non-finite values")
            bbox = json.loads(row["bbox_json"])
            if (
                not isinstance(bbox, list)
                or len(bbox) != 4
                or any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in bbox)
                or not 0 <= bbox[0] < bbox[2] <= 1
                or not 0 <= bbox[1] < bbox[3] <= 1
            ):
                raise ValueError(f"Face {row['id']} has an invalid bounding box")
            candidates.append(
                {
                    "face_id": int(row["id"]),
                    "image_id": int(row["image_id"]),
                    "bbox": [float(value) for value in bbox],
                    "embedding": values,
                    "model_id": str(row["embedding_model_id"]),
                    "preprocessing_version": str(row["embedding_preprocessing_version"]),
                }
            )
        return candidates

    def create_face_identity_review_pairs(
        self,
        project_id: str,
        pairs: Sequence[Mapping[str, Any]],
    ) -> int:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        def insert(conn) -> int:
            project = conn.execute(
                "SELECT settings_json FROM projects WHERE id=?",
                (project_id,),
            ).fetchone()
            if project is None:
                raise KeyError(project_id)
            settings = json.loads(project["settings_json"] or "{}")
            if not isinstance(settings, dict):
                raise ValueError(f"Project {project_id} has invalid settings_json")
            if not settings.get("face_identity_enabled", False):
                raise PermissionError("Face identity matching is disabled for this project")
            existing = conn.execute(
                "SELECT 1 FROM face_identity_pair_reviews WHERE project_id=? LIMIT 1",
                (project_id,),
            ).fetchone()
            if existing is not None:
                return 0
            conn.executemany(
                """INSERT INTO face_identity_pair_reviews(
                       project_id, left_face_id, right_face_id, left_image_id, right_image_id,
                       left_bbox_json, right_bbox_json, similarity, sample_stratum, model_id,
                       preprocessing_version, created_at, updated_at
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                [
                    (
                        project_id,
                        pair["left_face_id"],
                        pair["right_face_id"],
                        pair["left_image_id"],
                        pair["right_image_id"],
                        json.dumps(pair["left_bbox"], separators=(",", ":")),
                        json.dumps(pair["right_bbox"], separators=(",", ":")),
                        pair["similarity"],
                        pair["sample_stratum"],
                        pair["model_id"],
                        pair["preprocessing_version"],
                        now,
                        now,
                    )
                    for pair in pairs
                ],
            )
            return len(pairs)

        return self._write(insert)

    def face_identity_review_summary(self, project_id: str) -> dict[str, int]:
        with create_connection(self.db_path) as conn:
            row = conn.execute(
                """SELECT COUNT(*) AS total,
                          SUM(CASE WHEN label IS NOT NULL THEN 1 ELSE 0 END) AS labeled
                   FROM face_identity_pair_reviews WHERE project_id=?""",
                (project_id,),
            ).fetchone()
        total = int(row["total"] or 0)
        labeled = int(row["labeled"] or 0)
        return {"total": total, "labeled": labeled, "remaining": total - labeled}

    def list_face_identity_review_evidence(self, project_id: str) -> list[dict[str, Any]]:
        with create_connection(self.db_path) as conn:
            rows = conn.execute(
                """SELECT review.label, review.similarity, review.sample_stratum,
                          review.left_face_id, review.right_face_id,
                          review.left_image_id, review.right_image_id,
                          review.model_id, review.preprocessing_version,
                          left_person.id AS left_person_id,
                          right_person.id AS right_person_id
                   FROM face_identity_pair_reviews review
                   LEFT JOIN face_people left_assignment
                     ON left_assignment.face_id=review.left_face_id
                    AND left_assignment.assignment_source='model'
                    AND left_assignment.user_confirmed=0
                   LEFT JOIN people left_person
                     ON left_person.id=left_assignment.person_id
                    AND left_person.project_id=review.project_id
                   LEFT JOIN face_people right_assignment
                     ON right_assignment.face_id=review.right_face_id
                    AND right_assignment.assignment_source='model'
                    AND right_assignment.user_confirmed=0
                   LEFT JOIN people right_person
                     ON right_person.id=right_assignment.person_id
                    AND right_person.project_id=review.project_id
                   WHERE review.project_id=? AND review.label IS NOT NULL
                   ORDER BY review.id""",
                (project_id,),
            ).fetchall()
        return [
            {
                "label": str(row["label"]),
                "similarity": float(row["similarity"]),
                "sample_stratum": str(row["sample_stratum"]),
                "same_photo": int(row["left_image_id"]) == int(row["right_image_id"]),
                "left_face_id": int(row["left_face_id"]),
                "right_face_id": int(row["right_face_id"]),
                "model_id": str(row["model_id"]),
                "preprocessing_version": str(row["preprocessing_version"]),
                "left_person_id": int(row["left_person_id"]) if row["left_person_id"] is not None else None,
                "right_person_id": int(row["right_person_id"]) if row["right_person_id"] is not None else None,
            }
            for row in rows
        ]

    def list_face_identity_review_pairs(self, project_id: str) -> list[dict[str, Any]]:
        with create_connection(self.db_path) as conn:
            rows = conn.execute(
                """SELECT id, left_image_id, right_image_id, left_bbox_json, right_bbox_json, label
                   FROM face_identity_pair_reviews
                   WHERE project_id=? ORDER BY id""",
                (project_id,),
            ).fetchall()
        return [
            {
                "id": int(row["id"]),
                "left_image_id": int(row["left_image_id"]),
                "right_image_id": int(row["right_image_id"]),
                "left_bbox": json.loads(row["left_bbox_json"]),
                "right_bbox": json.loads(row["right_bbox_json"]),
                "label": row["label"],
            }
            for row in rows
        ]

    def label_face_identity_review_pair(
        self,
        project_id: str,
        pair_id: int,
        label: str | None,
    ) -> dict[str, Any] | None:
        if label not in {"same", "different", None}:
            raise ValueError("Face pair label must be 'same', 'different', or null")
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        def update(conn) -> dict[str, Any] | None:
            cursor = conn.execute(
                """UPDATE face_identity_pair_reviews SET label=?, updated_at=?
                   WHERE project_id=? AND id=?""",
                (label, now, project_id, pair_id),
            )
            if cursor.rowcount == 0:
                return None
            row = conn.execute(
                """SELECT id, left_image_id, right_image_id, left_bbox_json, right_bbox_json, label
                   FROM face_identity_pair_reviews WHERE project_id=? AND id=?""",
                (project_id, pair_id),
            ).fetchone()
            return {
                "id": int(row["id"]),
                "left_image_id": int(row["left_image_id"]),
                "right_image_id": int(row["right_image_id"]),
                "left_bbox": json.loads(row["left_bbox_json"]),
                "right_bbox": json.loads(row["right_bbox_json"]),
                "label": row["label"],
            }

        return self._write(update)

    def replace_face_people(
        self,
        project_id: str,
        groups: Sequence[Sequence[tuple[int, float | None]]],
        *,
        require_identity_opt_in: bool = False,
        merge_snapshot: Mapping[str, Any] | None = None,
        merge_overrides: Sequence[Sequence[int]] | None = None,
        merge_review: Mapping[str, Any] | None = None,
    ) -> int:
        def replace(conn) -> int:
            if require_identity_opt_in:
                project = conn.execute(
                    "SELECT settings_json FROM projects WHERE id=?",
                    (project_id,),
                ).fetchone()
                if project is None:
                    raise KeyError(project_id)
                settings = json.loads(project["settings_json"] or "{}")
                if not isinstance(settings, dict):
                    raise ValueError(f"Project {project_id} has invalid settings_json")
                if not settings.get("face_identity_enabled", False):
                    raise PermissionError("Face identity matching was disabled before groups could be saved")
            project_face_ids = {
                int(row[0])
                for row in conn.execute(
                    """SELECT f.id FROM faces f JOIN images i ON i.id=f.image_id
                       WHERE i.project_id=? AND i.file_state!='missing'""",
                    (project_id,),
                ).fetchall()
            }
            requested_face_ids = {
                int(member[0])
                for group in groups
                for member in group
            }
            if not requested_face_ids.issubset(project_face_ids):
                raise ValueError("Face identity groups contain face ids outside this project")
            if merge_snapshot is not None:
                existing_snapshot = conn.execute(
                    """SELECT model_id, preprocessing_version
                       FROM face_identity_group_merge_backups WHERE project_id=?""",
                    (project_id,),
                ).fetchone()
                if existing_snapshot is not None:
                    if (
                        existing_snapshot["model_id"] != merge_snapshot["model_id"]
                        or existing_snapshot["preprocessing_version"]
                        != merge_snapshot["preprocessing_version"]
                    ):
                        raise ValueError(
                            "An existing face-group merge backup uses different embedding provenance"
                        )
                else:
                    conn.execute(
                        """INSERT INTO face_identity_group_merge_backups(
                               project_id, model_id, preprocessing_version,
                               grouping_was_present, grouping_json, groups_json, created_at
                           ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                        (
                            project_id,
                            merge_snapshot["model_id"],
                            merge_snapshot["preprocessing_version"],
                            int(bool(merge_snapshot["grouping_was_present"])),
                            merge_snapshot.get("grouping_json"),
                            json.dumps(merge_snapshot["groups"], separators=(",", ":")),
                            datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        ),
                    )
            if merge_overrides is not None:
                normalized_overrides: list[list[int]] = []
                all_override_faces: set[int] = set()
                for override in merge_overrides:
                    face_ids = [int(face_id) for face_id in override]
                    if (
                        len(face_ids) < 2
                        or len(set(face_ids)) != len(face_ids)
                        or not set(face_ids).issubset(requested_face_ids)
                        or all_override_faces.intersection(face_ids)
                    ):
                        raise ValueError("Face-group merge overrides must be disjoint current model groups")
                    all_override_faces.update(face_ids)
                    normalized_overrides.append(sorted(face_ids))
                conn.execute(
                    "DELETE FROM face_identity_group_merge_overrides WHERE project_id=?",
                    (project_id,),
                )
                if normalized_overrides:
                    if merge_snapshot is None:
                        raise ValueError("Face-group merge overrides require a restore snapshot")
                    conn.executemany(
                        """INSERT INTO face_identity_group_merge_overrides(
                               project_id, model_id, preprocessing_version, face_ids_json, created_at
                           ) VALUES (?, ?, ?, ?, ?)""",
                        [
                            (
                                project_id,
                                merge_snapshot["model_id"],
                                merge_snapshot["preprocessing_version"],
                                json.dumps(face_ids, separators=(",", ":")),
                                datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                            )
                            for face_ids in normalized_overrides
                        ],
                    )
            if merge_review is not None:
                if merge_review.get("decision") != "merge":
                    raise ValueError("Applied face-group review must approve a merge")
                left_signature, right_signature = sorted(
                    (
                        str(merge_review["left_group_signature"]),
                        str(merge_review["right_group_signature"]),
                    )
                )
                now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                conn.execute(
                    """INSERT INTO face_identity_group_merge_reviews(
                           project_id, model_id, preprocessing_version,
                           left_group_signature, right_group_signature, decision,
                           similarity, created_at, updated_at
                       ) VALUES (?, ?, ?, ?, ?, 'merge', ?, ?, ?)
                       ON CONFLICT(
                           project_id, model_id, preprocessing_version,
                           left_group_signature, right_group_signature
                       ) DO UPDATE SET decision='merge', similarity=excluded.similarity,
                                       updated_at=excluded.updated_at""",
                    (
                        project_id,
                        merge_review["model_id"],
                        merge_review["preprocessing_version"],
                        left_signature,
                        right_signature,
                        merge_review["similarity"],
                        now,
                        now,
                    ),
                )
            conn.execute(
                """DELETE FROM face_people
                   WHERE user_confirmed=0
                     AND face_id IN (
                         SELECT f.id FROM faces f JOIN images i ON i.id=f.image_id
                         WHERE i.project_id=?
                     )""",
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
            now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            created = 0
            for group in groups:
                members = [(int(face_id), confidence) for face_id, confidence in group]
                if not members:
                    continue
                cursor = conn.execute(
                    """INSERT INTO people(project_id, display_name, user_confirmed, created_at, updated_at)
                       VALUES (?, NULL, 0, ?, ?)""",
                    (project_id, now, now),
                )
                person_id = int(cursor.lastrowid)
                conn.executemany(
                    """INSERT INTO face_people(face_id, person_id, assignment_source, confidence, user_confirmed)
                       VALUES (?, ?, 'model', ?, 0)""",
                    [(face_id, person_id, confidence) for face_id, confidence in members],
                )
                created += 1
            return created

        return self._write(replace)

    def restore_face_identity_group_merge_backup(self, project_id: str) -> int | None:
        def restore(conn) -> int | None:
            project = conn.execute(
                "SELECT settings_json FROM projects WHERE id=?",
                (project_id,),
            ).fetchone()
            if project is None:
                raise KeyError(project_id)
            settings = json.loads(project["settings_json"] or "{}")
            if not isinstance(settings, dict):
                raise ValueError(f"Project {project_id} has invalid settings_json")
            if not settings.get("face_identity_enabled", False):
                raise PermissionError("Face identity matching is disabled for this project")
            backup = conn.execute(
                """SELECT grouping_was_present, grouping_json, groups_json
                   FROM face_identity_group_merge_backups WHERE project_id=?""",
                (project_id,),
            ).fetchone()
            if backup is None:
                return None
            groups = json.loads(backup["groups_json"])
            if not isinstance(groups, list) or any(
                not isinstance(group, list)
                or not group
                or any(type(face_id) is not int or face_id <= 0 for face_id in group)
                for group in groups
            ):
                raise ValueError(f"Project {project_id} has invalid face-group backup data")
            face_ids = [face_id for group in groups for face_id in group]
            if len(set(face_ids)) != len(face_ids):
                raise ValueError(f"Project {project_id} has overlapping face-group backup data")
            current_face_ids = {
                int(row[0])
                for row in conn.execute(
                    """SELECT f.id FROM faces f JOIN images i ON i.id=f.image_id
                       WHERE i.project_id=? AND i.file_state!='missing'""",
                    (project_id,),
                ).fetchall()
            }
            if not set(face_ids).issubset(current_face_ids):
                raise ValueError(
                    "The saved grouping cannot be restored because face detections changed"
                )
            conn.execute(
                """DELETE FROM face_people
                   WHERE user_confirmed=0 AND face_id IN (
                       SELECT f.id FROM faces f
                       JOIN images i ON i.id=f.image_id AND i.project_id=?
                       WHERE i.file_state!='missing'
                   )""",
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
            now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            for group in groups:
                cursor = conn.execute(
                    """INSERT INTO people(project_id, display_name, user_confirmed, created_at, updated_at)
                       VALUES (?, NULL, 0, ?, ?)""",
                    (project_id, now, now),
                )
                person_id = int(cursor.lastrowid)
                conn.executemany(
                    """INSERT INTO face_people(
                           face_id, person_id, assignment_source, confidence, user_confirmed
                       ) VALUES (?, ?, 'model', NULL, 0)""",
                    [(face_id, person_id) for face_id in group],
                )
            if backup["grouping_was_present"]:
                settings["face_identity_grouping"] = json.loads(backup["grouping_json"])
            else:
                settings.pop("face_identity_grouping", None)
            conn.execute(
                "UPDATE projects SET settings_json=?, updated_at=? WHERE id=?",
                (json.dumps(settings, ensure_ascii=False), now, project_id),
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
            return len(groups)

        return self._write(restore)

    def list_face_groups(self, project_id: str) -> list[dict[str, Any]]:
        with create_connection(self.db_path) as conn:
            rows = conn.execute(
                """SELECT p.id AS person_id, COUNT(DISTINCT f.id) AS face_count,
                          COUNT(DISTINCT i.id) AS image_count,
                          (SELECT i2.id FROM face_people fp2
                           JOIN faces f2 ON f2.id=fp2.face_id
                           JOIN images i2 ON i2.id=f2.image_id
                           WHERE fp2.person_id=p.id AND i2.project_id=p.project_id
                             AND i2.file_state!='missing'
                           ORDER BY f2.id LIMIT 1) AS thumbnail_image_id,
                          (SELECT f2.bbox_json FROM face_people fp2
                           JOIN faces f2 ON f2.id=fp2.face_id
                           JOIN images i2 ON i2.id=f2.image_id
                           WHERE fp2.person_id=p.id AND i2.project_id=p.project_id
                             AND i2.file_state!='missing'
                           ORDER BY f2.id LIMIT 1) AS thumbnail_face_bbox
                   FROM people p
                   JOIN face_people fp ON fp.person_id=p.id
                   JOIN faces f ON f.id=fp.face_id
                   JOIN images i ON i.id=f.image_id
                   WHERE p.project_id=? AND i.project_id=? AND i.file_state!='missing'
                   GROUP BY p.id ORDER BY p.id""",
                (project_id, project_id),
            ).fetchall()
        groups = [dict(row) for row in rows]
        for group in groups:
            bbox = group.pop("thumbnail_face_bbox")
            group["thumbnail_face_bbox"] = json.loads(bbox) if bbox else []
        return groups

    def list_face_group_images(
        self,
        project_id: str,
        person_id: int,
        *,
        offset: int = 0,
        limit: int = 48,
    ) -> dict[str, Any] | None:
        if offset < 0:
            raise ValueError("Face group image offset must be non-negative")
        if not 1 <= limit <= 48:
            raise ValueError("Face group image limit must be between 1 and 48")

        with create_connection(self.db_path) as conn:
            person = conn.execute(
                "SELECT 1 FROM people WHERE project_id=? AND id=?",
                (project_id, person_id),
            ).fetchone()
            if person is None:
                return None
            total = int(
                conn.execute(
                    """SELECT COUNT(DISTINCT i.id)
                       FROM face_people fp
                       JOIN faces f ON f.id=fp.face_id
                       JOIN images i ON i.id=f.image_id
                       WHERE fp.person_id=? AND i.project_id=? AND i.file_state!='missing'""",
                    (person_id, project_id),
                ).fetchone()[0]
            )
            rows = conn.execute(
                """WITH page_images AS (
                       SELECT i.id
                       FROM face_people fp
                       JOIN faces f ON f.id=fp.face_id
                       JOIN images i ON i.id=f.image_id
                       WHERE fp.person_id=? AND i.project_id=? AND i.file_state!='missing'
                       GROUP BY i.id
                       ORDER BY i.id
                       LIMIT ? OFFSET ?
                   )
                   SELECT i.id, i.file_name, i.relative_path, f.bbox_json, f.id AS face_id,
                          d.decision,
                          (SELECT MIN(mi.moment_id)
                           FROM moment_images mi
                           JOIN moments m ON m.id=mi.moment_id
                           WHERE mi.image_id=i.id AND m.project_id=i.project_id) AS moment_id
                   FROM page_images page
                   JOIN images i ON i.id=page.id
                   JOIN faces f ON f.image_id=i.id
                   JOIN face_people fp ON fp.face_id=f.id
                   LEFT JOIN current_decisions d ON d.image_id=i.id
                   WHERE fp.person_id=? AND i.project_id=? AND i.file_state!='missing'
                   ORDER BY i.id, f.id""",
                (person_id, project_id, limit, offset, person_id, project_id),
            ).fetchall()
            page_image_ids = list(dict.fromkeys(int(row["id"]) for row in rows))
            score_rows = []
            recommendation_rows = []
            if page_image_ids:
                placeholders = ",".join("?" for _ in page_image_ids)
                score_rows = conn.execute(
                    f"""SELECT image_id, score_type, score, components_json,
                               explanation_json, created_at, id
                        FROM image_scores
                        WHERE profile_id='general' AND image_id IN ({placeholders})
                          AND score_type IN ('overall', 'technical', 'aesthetic', 'subject')
                        ORDER BY created_at DESC, id DESC""",
                    page_image_ids,
                ).fetchall()
                recommendation_rows = conn.execute(
                    f"""SELECT image_id, recommended, reason_json
                        FROM recommendations
                        WHERE profile_id='general' AND image_id IN ({placeholders})""",
                    page_image_ids,
                ).fetchall()
        images: dict[int, dict[str, Any]] = {}
        scores_by_image: dict[int, dict[str, Any]] = {}
        for row in score_rows:
            image_id = int(row["image_id"])
            score_type = str(row["score_type"])
            image_scores = scores_by_image.setdefault(image_id, {})
            if score_type in image_scores:
                continue
            explanation = json.loads(row["explanation_json"] or "{}")
            if not isinstance(explanation, dict):
                raise ValueError(f"Image {image_id} score explanation must be a JSON object")
            current = (
                explanation.get("scoring_revision") == CURRENT_SCORING_REVISION
                or explanation.get("scoring_revision") == "legacy"
            )
            image_scores[score_type] = {
                "score": row["score"] if current else None,
                "components": (
                    json.loads(row["components_json"] or "{}")
                    if current
                    else {}
                ),
                "explanation": explanation,
                "current": current,
            }
        recommendations_by_image = {
            int(row["image_id"]): row for row in recommendation_rows
        }
        for row in rows:
            image_id = int(row["id"])
            image = images.get(image_id)
            if image is None:
                image = {
                    "id": image_id,
                    "file_name": str(row["file_name"]),
                    "relative_path": str(row["relative_path"]),
                    "face_boxes": [],
                    "decision": row["decision"],
                    "moment_id": (
                        int(row["moment_id"])
                        if row["moment_id"] is not None
                        else None
                    ),
                }
                image_scores = scores_by_image.get(image_id, {})
                overall = image_scores.get("overall", {})
                overall_explanation = overall.get("explanation", {})
                overall_eligible = (
                    overall.get("current") is True
                    and overall_explanation.get("ranking_eligible") is True
                )
                recommendation = recommendations_by_image.get(image_id)
                recommendation_reason = (
                    json.loads(recommendation["reason_json"] or "{}")
                    if recommendation is not None
                    else {}
                )
                image.update(
                    {
                        "overall_score": (
                            overall.get("score") if overall_eligible else None
                        ),
                        "component_scores": {
                            score_type: score["score"]
                            for score_type, score in image_scores.items()
                            if score_type != "overall"
                            and score.get("current") is True
                            and score.get("score") is not None
                        },
                        "recommended": (
                            bool(recommendation["recommended"])
                            if recommendation is not None and overall_eligible
                            else None
                        ),
                        "recommendation_role": (
                            recommendation_reason.get("role")
                            if overall_eligible
                            else None
                        ),
                        "recommendation_rank": (
                            recommendation_reason.get("rank")
                            if overall_eligible
                            else None
                        ),
                        "recommendation_reason": (
                            recommendation_reason if overall_eligible else {}
                        ),
                    }
                )
                images[image_id] = image
            image["face_boxes"].append(json.loads(row["bbox_json"] or "[]"))
        page = list(images.values())
        return {
            "images": page,
            "offset": offset,
            "limit": limit,
            "total": total,
            "has_more": offset + len(page) < total,
        }

    def list_face_signals(self, image_ids: Sequence[int]) -> dict[int, dict[str, Any]]:
        if not image_ids:
            return {}
        placeholders = ",".join("?" for _ in image_ids)
        with create_connection(self.db_path) as conn:
            rows = conn.execute(
                f"SELECT image_id, detector_model_id, bbox_json, face_size_px, quality_json FROM faces WHERE image_id IN ({placeholders})",
                list(image_ids),
            ).fetchall()
        signals: dict[int, dict[str, Any]] = {}
        for row in rows:
            image_id = int(row["image_id"])
            quality = json.loads(row["quality_json"] or "{}")
            aggregate = signals.setdefault(
                image_id,
                {
                    "face_count": 0,
                    "largest_face_px": 0.0,
                    "face_sharpness": [],
                    "smile": [],
                    "closed_eyes": [],
                    "gaze": [],
                    "model_ids": [],
                },
            )
            model_id = str(row["detector_model_id"])
            if model_id not in aggregate["model_ids"]:
                aggregate["model_ids"].append(model_id)
            aggregate["face_count"] = int(aggregate["face_count"]) + 1
            aggregate["largest_face_px"] = max(float(aggregate["largest_face_px"]), float(row["face_size_px"] or 0.0))
            if quality.get("sharp") is not None:
                aggregate["face_sharpness"].append(float(quality["sharp"]))
            if quality.get("smile") is not None:
                aggregate["smile"].append(float(quality["smile"]))
            if quality.get("blink") is not None:
                aggregate["closed_eyes"].append(float(quality["blink"]))
            if quality.get("gaze") is not None:
                aggregate["gaze"].append(float(quality["gaze"]))
        return signals

    def replace_image_groups(self, project_id: str, relation_type: str, groups: Sequence[Sequence[int]]) -> int:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        def replace(conn) -> int:
            created = 0
            conn.execute(
                "DELETE FROM image_groups WHERE project_id=? AND relation_type=? AND created_by='picpick'",
                (project_id, relation_type),
            )
            for members in groups:
                image_ids = sorted({int(image_id) for image_id in members})
                if len(image_ids) < 2:
                    continue
                cursor = conn.execute(
                    "INSERT INTO image_groups(project_id, relation_type, created_by, confidence, created_at) VALUES (?, ?, 'picpick', 1.0, ?)",
                    (project_id, relation_type, now),
                )
                group_id = int(cursor.lastrowid)
                conn.executemany(
                    "INSERT INTO image_group_members(group_id, image_id) VALUES (?, ?)",
                    [(group_id, image_id) for image_id in image_ids],
                )
                created += 1
            return created

        return self._write(replace)

    def list_embedding_vectors(
        self,
        project_id: str,
        *,
        model_id: str | None = None,
        preprocessing_version: str | None = None,
    ) -> list[dict[str, Any]]:
        query = "SELECT e.image_id, e.model_id, e.model_version, e.preprocessing_version, e.dimension, e.dtype, e.vector, e.normalized FROM image_embeddings e JOIN images i ON i.id=e.image_id WHERE i.project_id=? AND i.file_state!='missing'"
        parameters: list[Any] = [project_id]
        if model_id is not None:
            query += " AND e.model_id=?"
            parameters.append(model_id)
        if preprocessing_version is not None:
            query += " AND e.preprocessing_version=?"
            parameters.append(preprocessing_version)
        query += " ORDER BY e.image_id"
        with create_connection(self.db_path) as conn:
            rows = conn.execute(query, parameters).fetchall()
        return [dict(row) for row in rows]

    def upsert_embedding(
        self,
        image_id: int,
        model_id: str,
        model_version: str,
        preprocessing_version: str,
        vector: Sequence[float],
        *,
        dtype: str = "float32",
        normalized: bool = True,
    ) -> None:
        self.upsert_embeddings(
            [(image_id, vector)],
            model_id,
            model_version,
            preprocessing_version,
            dtype=dtype,
            normalized=normalized,
        )

    def upsert_embeddings(
        self,
        embeddings: Sequence[tuple[int, Sequence[float]]],
        model_id: str,
        model_version: str,
        preprocessing_version: str,
        *,
        dtype: str = "float32",
        normalized: bool = True,
    ) -> None:
        formats = {"float16": "e", "float32": "f", "float64": "d"}
        format_code = formats.get(dtype.lower())
        if format_code is None:
            raise ValueError(f"Unsupported embedding dtype: {dtype}")
        records = []
        for image_id, vector in embeddings:
            values = [float(value) for value in vector]
            if not values or any(not math.isfinite(value) for value in values):
                raise ValueError("Embedding vectors must contain finite values")
            payload = struct.pack(f"<{len(values)}{format_code}", *values)
            records.append(
                (
                    image_id,
                    model_id,
                    model_version,
                    preprocessing_version,
                    len(values),
                    dtype.lower(),
                    payload,
                    int(normalized),
                    datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                )
            )
        if not records:
            return
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        def upsert(conn) -> None:
            registered = conn.execute("SELECT 1 FROM model_registry WHERE id=?", (model_id,)).fetchone()
            if registered is None:
                raise ValueError(f"Model is not registered: {model_id}")
            conn.executemany(
                """INSERT INTO image_embeddings(
                    image_id, model_id, model_version, preprocessing_version, dimension, dtype,
                    vector, normalized, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(image_id, model_id, model_version, preprocessing_version) DO UPDATE SET
                    dimension=excluded.dimension, dtype=excluded.dtype, vector=excluded.vector,
                    normalized=excluded.normalized, created_at=excluded.created_at""",
                [(*record[:-1], now) for record in records],
            )

        self._write(upsert)

    def replace_events(self, project_id: str, groups: Sequence[dict[str, Any]]) -> dict[int, int]:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        def replace(conn) -> dict[int, int]:
            image_to_event: dict[int, int] = {}
            protected_event_predicate = "e.user_locked=1 OR EXISTS (SELECT 1 FROM event_images locked_ei WHERE locked_ei.event_id=e.id AND locked_ei.user_locked=1) OR EXISTS (SELECT 1 FROM moments locked_m WHERE locked_m.event_id=e.id AND locked_m.user_locked=1)"
            locked_rows = conn.execute(
                f"SELECT ei.image_id FROM event_images ei JOIN events e ON e.id=ei.event_id WHERE e.project_id=? AND ({protected_event_predicate})",
                (project_id,),
            ).fetchall()
            locked_images = {int(row[0]) for row in locked_rows}
            conn.execute(
                f"DELETE FROM moments WHERE project_id=? AND user_locked=0 AND event_id IN (SELECT e.id FROM events e WHERE e.project_id=? AND NOT ({protected_event_predicate}))",
                (project_id, project_id),
            )
            conn.execute(
                f"DELETE FROM events AS e WHERE e.project_id=? AND NOT ({protected_event_predicate})",
                (project_id,),
            )
            for group in groups:
                image_ids = [int(value) for value in group["image_ids"] if int(value) not in locked_images]
                if not image_ids:
                    continue
                cursor = conn.execute(
                    "INSERT INTO events(project_id, title, start_at, end_at, grouping_method, confidence, user_locked, created_at) VALUES (?, ?, ?, ?, ?, ?, 0, ?)",
                    (
                        project_id,
                        group.get("title"),
                        group.get("start_at"),
                        group.get("end_at"),
                        group.get("grouping_method", "time_gap"),
                        group.get("confidence", 1.0),
                        now,
                    ),
                )
                event_id = int(cursor.lastrowid)
                conn.executemany(
                    "INSERT INTO event_images(event_id, image_id, position, membership_source) VALUES (?, ?, ?, 'model')",
                    [(event_id, image_id, position) for position, image_id in enumerate(image_ids)],
                )
                image_to_event.update({image_id: event_id for image_id in image_ids})
            return image_to_event

        return self._write(replace)

    def list_event_images(self, event_id: int) -> tuple[str | None, list[dict[str, Any]]]:
        with create_connection(self.db_path) as conn:
            event = conn.execute("SELECT project_id FROM events WHERE id=?", (event_id,)).fetchone()
            rows = conn.execute(
                """SELECT i.id, i.captured_at, i.captured_at_source, i.captured_at_timezone_known,
                          i.canonical_path FROM event_images ei JOIN images i ON i.id=ei.image_id
                   WHERE ei.event_id=? AND i.file_state!='missing' ORDER BY i.captured_at, i.id""",
                (event_id,),
            ).fetchall()
        return (str(event[0]) if event is not None else None, [dict(row) for row in rows])

    def list_event_embedding_vectors(
        self,
        event_id: int,
        *,
        model_id: str | None = None,
        preprocessing_version: str | None = None,
    ) -> list[dict[str, Any]]:
        query = "SELECT e.image_id, e.model_id, e.model_version, e.preprocessing_version, e.dimension, e.dtype, e.vector, e.normalized FROM image_embeddings e JOIN event_images ei ON ei.image_id=e.image_id WHERE ei.event_id=?"
        parameters: list[Any] = [event_id]
        if model_id is not None:
            query += " AND e.model_id=?"
            parameters.append(model_id)
        if preprocessing_version is not None:
            query += " AND e.preprocessing_version=?"
            parameters.append(preprocessing_version)
        query += " ORDER BY e.image_id"
        with create_connection(self.db_path) as conn:
            rows = conn.execute(query, parameters).fetchall()
        return [dict(row) for row in rows]

    def list_project_event_memberships(self, project_id: str) -> dict[int, int]:
        with create_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT ei.image_id, ei.event_id FROM event_images ei JOIN events e ON e.id=ei.event_id WHERE e.project_id=?",
                (project_id,),
            ).fetchall()
        return {int(row[0]): int(row[1]) for row in rows}

    def list_project_event_ids(self, project_id: str) -> list[int]:
        with create_connection(self.db_path) as conn:
            rows = conn.execute("SELECT id FROM events WHERE project_id=? ORDER BY start_at, id", (project_id,)).fetchall()
        return [int(row[0]) for row in rows]

    def set_event_locked(self, event_id: int, locked: bool = True) -> None:
        self._write(lambda conn: conn.execute("UPDATE events SET user_locked=? WHERE id=?", (int(locked), event_id)))

    def set_moment_locked(self, moment_id: int, locked: bool = True) -> None:
        self._write(lambda conn: conn.execute("UPDATE moments SET user_locked=? WHERE id=?", (int(locked), moment_id)))

    def edit_event_membership(self, event_id: int, image_ids: Sequence[int]) -> None:
        def edit(conn) -> None:
            exists = conn.execute("SELECT 1 FROM events WHERE id=?", (event_id,)).fetchone()
            if exists is None:
                raise KeyError(f"Unknown event id: {event_id}")
            conn.execute("DELETE FROM event_images WHERE event_id=?", (event_id,))
            conn.executemany(
                "INSERT INTO event_images(event_id, image_id, position, membership_source, user_locked) VALUES (?, ?, ?, 'user', 1)",
                [(event_id, int(image_id), position) for position, image_id in enumerate(dict.fromkeys(image_ids))],
            )
            conn.execute("UPDATE events SET user_locked=1 WHERE id=?", (event_id,))

        self._write(edit)

    def edit_moment_membership(self, moment_id: int, image_ids: Sequence[int]) -> None:
        def edit(conn) -> None:
            exists = conn.execute("SELECT 1 FROM moments WHERE id=?", (moment_id,)).fetchone()
            if exists is None:
                raise KeyError(f"Unknown moment id: {moment_id}")
            conn.execute("DELETE FROM moment_images WHERE moment_id=?", (moment_id,))
            conn.executemany(
                "INSERT INTO moment_images(moment_id, image_id, position, membership_source) VALUES (?, ?, ?, 'user')",
                [(moment_id, int(image_id), position) for position, image_id in enumerate(dict.fromkeys(image_ids))],
            )
            conn.execute("UPDATE moments SET user_locked=1 WHERE id=?", (moment_id,))

        self._write(edit)

    def replace_moments(
        self,
        project_id: str,
        groups: Sequence[dict[str, Any]],
        *,
        image_to_event: dict[int, int] | None = None,
        event_id: int | None = None,
    ) -> list[int]:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        image_to_event = image_to_event or {}
        def replace(conn) -> list[int]:
            created_ids: list[int] = []
            locked_query = "SELECT mi.image_id FROM moment_images mi JOIN moments m ON m.id=mi.moment_id WHERE m.project_id=? AND m.user_locked=1"
            locked_parameters: list[Any] = [project_id]
            if event_id is not None:
                locked_query += " AND m.event_id=?"
                locked_parameters.append(event_id)
            locked_rows = conn.execute(locked_query, locked_parameters).fetchall()
            locked_images = {int(row[0]) for row in locked_rows}
            if event_id is None:
                conn.execute("DELETE FROM moments WHERE project_id=? AND user_locked=0", (project_id,))
            else:
                conn.execute("DELETE FROM moments WHERE project_id=? AND event_id=? AND user_locked=0", (project_id, event_id))
            for group in groups:
                image_ids = [int(value) for value in group["image_ids"] if int(value) not in locked_images]
                if not image_ids:
                    continue
                event_ids = {image_to_event[image_id] for image_id in image_ids if image_id in image_to_event}
                group_event_id = event_id if event_id is not None else (next(iter(event_ids)) if len(event_ids) == 1 else None)
                cursor = conn.execute(
                    "INSERT INTO moments(project_id, event_id, title, start_at, end_at, grouping_method, confidence, user_locked, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?)",
                    (
                        project_id,
                        group_event_id,
                        group.get("title"),
                        group.get("start_at"),
                        group.get("end_at"),
                        group.get("grouping_method", "time_gap"),
                        group.get("confidence", 1.0),
                        now,
                    ),
                )
                moment_id = int(cursor.lastrowid)
                conn.executemany(
                    "INSERT INTO moment_images(moment_id, image_id, position, membership_source) VALUES (?, ?, ?, 'model')",
                    [(moment_id, image_id, position) for position, image_id in enumerate(image_ids)],
                )
                created_ids.append(moment_id)
            return created_ids

        return self._write(replace)

    def get_scoring_images(self, image_ids: Sequence[int]) -> list[dict[str, Any]]:
        if not image_ids:
            return []
        placeholders = ",".join("?" for _ in image_ids)
        with create_connection(self.db_path) as conn:
            rows = conn.execute(
                f"SELECT id, captured_at, width, height, source_kind FROM images WHERE id IN ({placeholders}) ORDER BY id",
                list(image_ids),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_saved_scoring_signals(
        self,
        image_ids: Sequence[int],
        profile_id: str,
    ) -> dict[int, dict[str, Any]]:
        if not image_ids:
            return {}
        placeholders = ",".join("?" for _ in image_ids)
        with create_connection(self.db_path) as conn:
            rows = conn.execute(
                f"""SELECT image_id, score_type, score, confidence, explanation_json
                    FROM image_scores
                    WHERE image_id IN ({placeholders}) AND profile_id=?
                      AND score_type IN ('technical', 'aesthetic', 'subject')
                    ORDER BY created_at DESC, id DESC""",
                [*image_ids, profile_id],
            ).fetchall()
        signals: dict[int, dict[str, Any]] = {}
        seen: set[tuple[int, str]] = set()
        for row in rows:
            image_id = int(row["image_id"])
            score_type = str(row["score_type"])
            key = (image_id, score_type)
            if key in seen:
                continue
            seen.add(key)
            explanation = json.loads(row["explanation_json"] or "{}")
            if not isinstance(explanation, dict):
                raise ValueError(f"Image {image_id} score explanation must be a JSON object")
            if explanation.get("scoring_revision") != CURRENT_SCORING_REVISION:
                continue
            signal = signals.setdefault(image_id, {})
            if score_type == "technical" and explanation.get("diagnostics") is not None:
                signal["technical_diagnostics"] = explanation["diagnostics"]
            if row["score"] is None:
                continue
            signal[score_type] = float(row["score"])
            confidence_by_component = signal.setdefault("component_confidence", {})
            if row["confidence"] is not None:
                confidence_by_component[score_type] = float(row["confidence"])
            evidence = explanation.get("model_evidence")
            if evidence is not None:
                model_evidence = signal.setdefault("model_evidence", {})
                if isinstance(evidence, dict):
                    model_evidence[score_type] = evidence
        return signals

    def save_scores(self, scores: Sequence[dict[str, Any]]) -> None:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        def save(conn) -> None:
            for score in scores:
                conn.execute(
                    """INSERT INTO image_scores(
                        image_id, profile_id, score_type, score, confidence, scope_type, scope_id,
                        components_json, flags_json, explanation_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, 'image', ?, ?, ?, ?, ?)
                    ON CONFLICT(image_id, profile_id, score_type, scope_type, scope_id) DO UPDATE SET
                        score=excluded.score, confidence=excluded.confidence,
                        components_json=excluded.components_json, flags_json=excluded.flags_json,
                        explanation_json=excluded.explanation_json, created_at=excluded.created_at""",
                    (
                        score["image_id"],
                        score["profile_id"],
                        score["score_type"],
                        score["score"],
                        score["confidence"],
                        score["image_id"],
                        score["components_json"],
                        score["flags_json"],
                        score["explanation_json"],
                        now,
                    ),
                )

        self._write(save)

    def list_project_moment_ids(self, project_id: str) -> list[int]:
        with create_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT id FROM moments WHERE project_id=? ORDER BY start_at, id",
                (project_id,),
            ).fetchall()
        return [int(row[0]) for row in rows]

    def save_recommendations(
        self,
        profile_id: str,
        selected_image_ids: Sequence[int],
        *,
        moment_recommendations: Mapping[int, Mapping[str, Any]] | None = None,
    ) -> int:
        selected = {int(image_id) for image_id in selected_image_ids}
        moment_recommendations = moment_recommendations or {}
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        def save(conn) -> int:
            image_rows = conn.execute(
                """SELECT i.id, MIN(mi.moment_id) AS moment_id
                   FROM images i
                   LEFT JOIN moment_images mi ON mi.image_id=i.id
                   WHERE i.file_state='present'"""
                + " GROUP BY i.id"
            ).fetchall()
            conn.executemany(
                """INSERT INTO recommendations(image_id, profile_id, recommended, reason_json, created_at)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(image_id, profile_id) DO UPDATE SET
                     recommended=excluded.recommended,
                     reason_json=excluded.reason_json,
                     created_at=excluded.created_at""",
                [
                    (
                        int(row["id"]),
                        profile_id,
                        int(
                            int(row["id"]) in selected
                            or moment_recommendations.get(int(row["id"]), {}).get("role")
                            == "primary"
                        ),
                        json.dumps(
                            {
                                "method": "moment_and_album",
                                "target_profile": profile_id,
                                "album_selected": int(row["id"]) in selected,
                                "moment_id": (
                                    int(row["moment_id"])
                                    if row["moment_id"] is not None
                                    else None
                                ),
                                **dict(moment_recommendations.get(int(row["id"]), {})),
                            },
                            sort_keys=True,
                        ),
                        now,
                    )
                    for row in image_rows
                ],
            )
            return len(selected)

        return self._write(save)

    def get_album_candidates(self, moment_ids: Sequence[int], profile_id: str = "general") -> list[dict[str, Any]]:
        if not moment_ids:
            return []
        placeholders = ",".join("?" for _ in moment_ids)
        with create_connection(self.db_path) as conn:
            rows = conn.execute(
                f"""SELECT i.id, i.captured_at, mi.moment_id,
                           (SELECT s.score FROM image_scores s WHERE s.image_id=i.id AND s.profile_id=? AND s.score_type='overall' ORDER BY s.created_at DESC, s.id DESC LIMIT 1) AS score,
                           (SELECT s.explanation_json FROM image_scores s WHERE s.image_id=i.id AND s.profile_id=? AND s.score_type='overall' ORDER BY s.created_at DESC, s.id DESC LIMIT 1) AS score_explanation_json
                    FROM moment_images mi JOIN images i ON i.id=mi.image_id
                    WHERE mi.moment_id IN ({placeholders}) AND i.file_state!='missing'
                    ORDER BY i.captured_at, i.id""",
                [profile_id, profile_id, *moment_ids],
            ).fetchall()
        candidates: list[dict[str, Any]] = []
        for row in rows:
            candidate = dict(row)
            explanation_json = candidate.pop("score_explanation_json")
            explanation = json.loads(explanation_json) if explanation_json else {}
            candidate["ranking_eligible"] = (
                profile_id == "legacy"
                or (
                    isinstance(explanation, dict)
                    and explanation.get("scoring_revision") == CURRENT_SCORING_REVISION
                    and explanation.get("ranking_eligible") is True
                )
            )
            candidates.append(candidate)
        return candidates

    def list_album_embeddings(self, image_ids: Sequence[int]) -> list[dict[str, Any]]:
        if not image_ids:
            return []
        placeholders = ",".join("?" for _ in image_ids)
        with create_connection(self.db_path) as conn:
            rows = conn.execute(
                f"SELECT image_id, model_id, preprocessing_version, dimension, dtype, vector FROM image_embeddings WHERE image_id IN ({placeholders}) ORDER BY created_at DESC",
                list(image_ids),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_locked_album_images(self, album_id: int) -> list[int]:
        with create_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT image_id FROM album_images WHERE album_id=? AND user_locked=1 ORDER BY position",
                (album_id,),
            ).fetchall()
        return [int(row[0]) for row in rows]

    def persist_album_selection(self, album_id: int, selected: Sequence[dict[str, Any]]) -> None:
        def persist(conn) -> None:
            locked_rows = conn.execute(
                "SELECT image_id FROM album_images WHERE album_id=? AND user_locked=1",
                (album_id,),
            ).fetchall()
            locked_ids = {int(row[0]) for row in locked_rows}
            conn.execute("DELETE FROM album_images WHERE album_id=? AND user_locked=0", (album_id,))
            for position, item in enumerate(selected):
                image_id = int(item["image_id"])
                if image_id in locked_ids:
                    continue
                conn.execute(
                    "INSERT INTO album_images(album_id, image_id, position, selection_reason_json, user_locked) VALUES (?, ?, ?, ?, ?)",
                    (album_id, image_id, position, item["selection_reason_json"], int(bool(item.get("user_locked", False)))),
                )

        self._write(persist)


__all__ = ["IntelligenceRepository"]