from __future__ import annotations

import json
import math
from typing import Any, Mapping, Sequence

from picpick.core.ranking.legacy import explain_score, stage_score
from picpick.database.repositories.intelligence import IntelligenceRepository
from picpick.scoring import CURRENT_SCORING_REVISION

DEFAULT_PROFILE_WEIGHTS: dict[str, dict[str, float]] = {
    "general": {"technical": 0.40, "aesthetic": 0.25, "subject": 0.35},
    "wedding": {"technical": 0.30, "aesthetic": 0.20, "subject": 0.50},
    "travel": {"technical": 0.35, "aesthetic": 0.35, "subject": 0.30},
}


def _bounded(value: Any) -> float | None:
    if value is None:
        return None
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("Score signals must be finite")
    return max(0.0, min(1.0, result))


def _mean_present(values: Sequence[float | None]) -> tuple[float | None, float]:
    available = [value for value in values if value is not None]
    if not available:
        return None, 0.0
    return sum(available) / len(available), len(available) / len(values)


def _has_verified_technical_model(model_evidence: Any) -> bool:
    if not isinstance(model_evidence, Mapping):
        return False
    technical_evidence = model_evidence.get("technical")
    return (
        isinstance(technical_evidence, Mapping)
        and bool(technical_evidence.get("registry_id"))
        and technical_evidence.get("checksum_verification")
        in {"registry_expected", "human_confirmed", "registry_observed"}
    )


def score_components(
    signals: Mapping[str, Any],
    *,
    profile_id: str = "general",
    profile_weights: Mapping[str, float] | None = None,
) -> list[dict[str, Any]]:
    model_evidence = signals.get("model_evidence")
    if not isinstance(model_evidence, Mapping):
        model_evidence = {}
    technical_diagnostics = signals.get("technical_diagnostics")
    technical_model_verified = _has_verified_technical_model(model_evidence)
    provisional = bool(signals.get("provisional", True))
    if profile_id == "legacy":
        legacy = explain_score(dict(signals))
        return [
            {
                "score_type": "overall",
                "score": stage_score(dict(signals)),
                "confidence": 1.0,
                "components": legacy["components"],
                "flags": legacy["flags"],
                "explanation": {
                    "profile_id": "legacy",
                    "source": "legacy_stage_score",
                    "scoring_revision": "legacy",
                    "ranking_eligible": True,
                    "model_evidence": dict(model_evidence),
                    "provisional": provisional,
                    **legacy,
                },
            }
        ]

    technical = (
        _bounded(signals.get("technical"))
        if technical_model_verified
        else None
    )
    saved_confidence = signals.get("component_confidence")
    if not isinstance(saved_confidence, Mapping):
        saved_confidence = {}
    stored_technical_confidence = _bounded(saved_confidence.get("technical"))
    technical_confidence = (
        (1.0 if stored_technical_confidence is None else stored_technical_confidence)
        if technical is not None
        else 0.0
    )
    aesthetic = _bounded(signals.get("aesthetic"))
    subject_inputs = [
        _bounded(signals.get("subject_visibility")),
        _bounded(signals.get("face_agg")),
        _bounded(signals.get("faces_present")),
        None if signals.get("eyes_open") is None else _bounded(signals.get("eyes_open")),
    ]
    subject, subject_confidence = _mean_present(subject_inputs)
    if subject is None and signals.get("subject") is not None:
        subject = _bounded(signals.get("subject"))
        stored_confidence = _bounded(saved_confidence.get("subject"))
        subject_confidence = 1.0 if stored_confidence is None else stored_confidence
    if aesthetic is not None:
        aesthetic = _bounded(aesthetic)
    face_evidence = signals.get("face_evidence")
    flags: list[str] = []
    if isinstance(face_evidence, dict):
        if face_evidence.get("smile_available") and float(face_evidence.get("smile") or 0.0) >= 0.65:
            flags.append("smiling")
        if face_evidence.get("face_count", 0) == 0:
            flags.append("no faces detected")
    component_values = {
        "technical": (technical, technical_confidence),
        "aesthetic": (aesthetic, 1.0 if aesthetic is not None else 0.0),
        "subject": (subject, subject_confidence),
    }
    weights = dict(profile_weights or DEFAULT_PROFILE_WEIGHTS.get(profile_id, DEFAULT_PROFILE_WEIGHTS["general"]))
    if any(not math.isfinite(float(weight)) or float(weight) < 0.0 for weight in weights.values()):
        raise ValueError("Profile weights must be finite and non-negative")
    weighted_components = [
        name for name in component_values if weights.get(name, 0.0) > 0.0
    ]
    missing_components = [
        name for name, (value, _) in component_values.items() if value is None
    ]
    missing_weighted_components = [
        name for name in weighted_components if component_values[name][0] is None
    ]
    overall: float | None = None
    confidence: float | None = None
    contributions: dict[str, float] = {}
    total_weight = sum(weights[name] for name in weighted_components)
    if total_weight > 0.0 and not missing_weighted_components:
        overall = 0.0
        confidence = 0.0
        for name in weighted_components:
            value, component_confidence = component_values[name]
            normalized_weight = weights[name] / total_weight
            contributions[name] = normalized_weight * value
            overall += contributions[name]
            confidence += normalized_weight * component_confidence

    results: list[dict[str, Any]] = []
    for name, (value, component_confidence) in component_values.items():
        results.append(
            {
                "score_type": name,
                "score": value,
                "confidence": component_confidence if value is not None else None,
                "components": {name: value} if value is not None else {},
                "flags": (
                    list(signals.get("technical_flags", []))
                    if name == "technical" and isinstance(signals.get("technical_flags"), list)
                    else flags if name == "subject" else []
                ),
                "explanation": {
                    "profile_id": profile_id,
                    "scoring_revision": CURRENT_SCORING_REVISION,
                    "component": name,
                    "available": value is not None,
                    "confidence": component_confidence if value is not None else None,
                    "confidence_kind": "signal_coverage",
                    "source_kind": signals.get("source_kind"),
                    "face_evidence": face_evidence,
                    "model_evidence": model_evidence.get(name),
                    "diagnostics": (
                        technical_diagnostics if name == "technical" else None
                    ),
                    "provisional": provisional,
                },
            }
        )
    results.append(
        {
            "score_type": "overall",
            "score": overall,
            "confidence": confidence if overall is not None else None,
            "components": contributions,
            "flags": flags,
            "explanation": {
                "profile_id": profile_id,
                "scoring_revision": CURRENT_SCORING_REVISION,
                "available": overall is not None,
                "ranking_eligible": overall is not None,
                "confidence_kind": "signal_coverage",
                "profile_weights": weights,
                "normalized_contributions": contributions,
                "missing_components": missing_components,
                "missing_weighted_components": missing_weighted_components,
                "source_kind": signals.get("source_kind"),
                "face_evidence": face_evidence,
                "model_evidence": dict(model_evidence),
                "component_diagnostics": (
                    {"technical": technical_diagnostics}
                    if technical_diagnostics is not None
                    else {}
                ),
                "provisional": provisional,
            },
        }
    )
    return results


class Ranker:
    def __init__(self, db_path: str) -> None:
        self.repository = IntelligenceRepository(db_path)

    def score(
        self,
        image_ids: Sequence[int],
        profile_id: str = "general",
        *,
        signals_by_image: Mapping[int, Mapping[str, Any]] | None = None,
        profile_weights: Mapping[str, float] | None = None,
    ) -> list[dict[str, Any]]:
        signals_by_image = signals_by_image or {}
        images = self.repository.get_scoring_images(image_ids)
        saved: list[dict[str, Any]] = []
        output: list[dict[str, Any]] = []
        project_settings = self.repository.get_project_settings(image_ids)
        face_detection_enabled = bool(project_settings.get("face_detection_enabled", False))
        face_quality_enabled = bool(project_settings.get("face_quality_enabled", False))
        face_analysis_complete = (
            face_detection_enabled
            and self.repository.has_complete_face_analysis(image_ids)
        )
        face_signals = (
            self.repository.list_face_signals(image_ids)
            if face_detection_enabled
            else {}
        )
        for image in images:
            image_id = int(image["id"])
            signals = {"source_kind": image.get("source_kind"), **signals_by_image.get(image_id, {})}
            face = face_signals.get(image_id)
            if face is not None and not face_quality_enabled:
                face["face_sharpness"] = []
                face["smile"] = []
                face["closed_eyes"] = []
                face["gaze"] = []
            if face:
                face_count = int(face["face_count"])
                signals["faces_present"] = 1.0 if face_count > 0 else 0.0
                smile_values = list(face["smile"])
                if smile_values:
                    signals["smile"] = sum(smile_values) / len(smile_values)
                    signals["face_agg"] = float(signals["smile"])
                else:
                    signals["face_agg"] = None
                sharp_values = list(face["face_sharpness"])
                if sharp_values:
                    signals["face_sharpness"] = sum(sharp_values) / len(sharp_values)
                closed_eyes = list(face["closed_eyes"])
                signals["eyes_open"] = (
                    1.0 - sum(closed_eyes) / len(closed_eyes)
                    if closed_eyes
                    else None
                )
                signals["face_count"] = face_count
                signals["largest_face_px"] = float(face["largest_face_px"])
                signals["face_evidence"] = {
                    "available": True,
                    "face_count": face_count,
                    "smile_available": bool(smile_values),
                    "smile": float(sum(smile_values) / len(smile_values)) if smile_values else None,
                    "closed_eyes_available": bool(face["closed_eyes"]),
                    "gaze_available": bool(face["gaze"]),
                    "model_ids": list(face.get("model_ids", [])),
                    "provisional": True,
                }
                existing_model_evidence = signals.get("model_evidence")
                model_evidence = (
                    dict(existing_model_evidence)
                    if isinstance(existing_model_evidence, Mapping)
                    else {}
                )
                model_evidence["subject"] = {
                    "model_ids": list(face.get("model_ids", [])),
                    "provisional": True,
                }
                signals["model_evidence"] = model_evidence
            else:
                signals["faces_present"] = 0.0 if face_analysis_complete else None
                signals["face_agg"] = None
                signals["eyes_open"] = None
                signals["face_count"] = 0 if face_analysis_complete else None
                signals["largest_face_px"] = 0.0 if face_analysis_complete else None
                signals["face_evidence"] = {
                    "available": face_analysis_complete,
                    "face_count": 0 if face_analysis_complete else None,
                    "smile_available": False,
                    "smile": None,
                    "closed_eyes_available": False,
                    "gaze_available": False,
                    "model_ids": [],
                    "detection_status": (
                        "completed_no_faces"
                        if face_analysis_complete
                        else "unavailable"
                    ),
                    "provisional": True,
                }
                if face_analysis_complete:
                    existing_model_evidence = signals.get("model_evidence")
                    model_evidence = (
                        dict(existing_model_evidence)
                        if isinstance(existing_model_evidence, Mapping)
                        else {}
                    )
                    model_evidence["subject"] = {
                        "source": "completed_face_detection",
                        "detection_result": "no_faces_detected",
                        "model_ids": [],
                        "provisional": True,
                    }
                    signals["model_evidence"] = model_evidence
            component_scores = score_components(signals, profile_id=profile_id, profile_weights=profile_weights)
            for component in component_scores:
                record = {
                    "image_id": image_id,
                    "profile_id": profile_id,
                    **component,
                    "components_json": json.dumps(component["components"], sort_keys=True),
                    "flags_json": json.dumps(component["flags"], sort_keys=True),
                    "explanation_json": json.dumps(component["explanation"], sort_keys=True),
                }
                saved.append(record)
                output.append(
                    {
                        key: record[key]
                        for key in (
                            "image_id", "profile_id", "score_type", "score", "confidence",
                            "components", "flags", "explanation",
                        )
                    }
                )
        self.repository.save_scores(saved)
        return output


__all__ = ["DEFAULT_PROFILE_WEIGHTS", "Ranker", "score_components"]