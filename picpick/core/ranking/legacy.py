from __future__ import annotations

from typing import Any


def photo_terms(image: dict[str, Any]) -> dict[str, float | None]:
    face_agg = float(image.get("face_agg", 0.5) or 0.5)
    sharpness_vs_best = float(image.get("sharpness_vs_best", 0.5) or 0.5)
    aesthetic = image.get("aesthetic")
    if aesthetic is not None:
        aesthetic = float(aesthetic)
    faces_present = float(image.get("faces_present", 0.0) or 0.0)
    closed_eyes = float(image.get("closed_eyes", 0.0) or 0.0)
    cut_off = float(image.get("cut_off", 0.0) or 0.0)
    blur_penalty = float(image.get("blur_penalty", 0.0) or 0.0)
    return {
        "face_agg": face_agg,
        "sharpness_vs_best": sharpness_vs_best,
        "aesthetic": aesthetic,
        "faces_present": faces_present,
        "closed_eyes": closed_eyes,
        "cut_off": cut_off,
        "blur_penalty": blur_penalty,
    }


def stage_score(image: dict[str, Any]) -> float:
    terms = photo_terms(image)
    score = 0.50 * terms["face_agg"] + 0.25 * terms["sharpness_vs_best"] + 0.10 * terms["faces_present"]
    if terms["aesthetic"] is not None:
        score += 0.10 * terms["aesthetic"]
    score -= 0.08 * terms["closed_eyes"] + 0.08 * terms["cut_off"] + 0.05 * terms["blur_penalty"]
    return max(0.0, min(1.0, score))


def explain_score(image: dict[str, Any]) -> dict[str, Any]:
    terms = photo_terms(image)
    score = 0.50 * terms["face_agg"] + 0.25 * terms["sharpness_vs_best"] + 0.10 * terms["faces_present"]
    components = {
        "face_agg": 0.50 * terms["face_agg"],
        "sharpness_vs_best": 0.25 * terms["sharpness_vs_best"],
        "faces_present": 0.10 * terms["faces_present"],
    }
    if terms["aesthetic"] is not None:
        components["aesthetic"] = 0.10 * terms["aesthetic"]
        score += components["aesthetic"]
    components["closed_eyes_penalty"] = -0.08 * terms["closed_eyes"]
    components["cut_off_penalty"] = -0.08 * terms["cut_off"]
    components["blur_penalty"] = -0.05 * terms["blur_penalty"]
    score += components["closed_eyes_penalty"] + components["cut_off_penalty"] + components["blur_penalty"]
    score = max(0.0, min(1.0, score))
    explanation = {
        "score": round(score, 6),
        "components": {k: round(float(v), 6) for k, v in components.items()},
        "flags": [
            {"name": "closed_eyes", "value": terms["closed_eyes"]},
            {"name": "cut_off", "value": terms["cut_off"]},
            {"name": "blur_penalty", "value": terms["blur_penalty"]},
        ],
    }
    return explanation


__all__ = ["photo_terms", "stage_score", "explain_score"]
