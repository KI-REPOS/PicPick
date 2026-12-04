from __future__ import annotations

import json
import math
from itertools import combinations
from pathlib import Path
from typing import Hashable, Mapping, Sequence


def _pairs(groups: Sequence[Sequence[Hashable]]) -> set[frozenset[Hashable]]:
    return {frozenset(pair) for group in groups for pair in combinations(group, 2)}


def pairwise_clustering_f1(
    truth_groups: Sequence[Sequence[Hashable]],
    predicted_groups: Sequence[Sequence[Hashable]],
) -> dict[str, float]:
    truth = _pairs(truth_groups)
    predicted = _pairs(predicted_groups)
    true_positive = len(truth & predicted)
    precision = true_positive / len(predicted) if predicted else (1.0 if not truth else 0.0)
    recall = true_positive / len(truth) if truth else (1.0 if not predicted else 0.0)
    f1 = 0.0 if precision + recall == 0.0 else 2.0 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1}


def album_redundancy(
    selected_ids: Sequence[Hashable],
    similarities: Mapping[tuple[Hashable, Hashable], float],
    *,
    threshold: float = 0.9,
) -> float:
    pairs = list(combinations(selected_ids, 2))
    if not pairs:
        return 0.0
    redundant = 0
    for left, right in pairs:
        similarity = similarities.get((left, right), similarities.get((right, left), 0.0))
        if similarity >= threshold:
            redundant += 1
    return redundant / len(pairs)


def _score_for(scores: Mapping[Hashable, float | None], image_id: Hashable) -> float | None:
    value = scores.get(image_id)
    if value is None:
        return None
    score = float(value)
    if not math.isfinite(score):
        raise ValueError("Predicted scores must be finite or None")
    return score


def pairwise_ranking_accuracy(
    preferences: Sequence[tuple[Hashable, Hashable]],
    predicted_scores: Mapping[Hashable, float | None],
) -> dict[str, int | float | None]:
    preferred_wins = 0
    ties = 0
    missing_pairs = 0
    for preferred, other in preferences:
        if preferred == other:
            raise ValueError("A pairwise preference must contain two different images")
        preferred_score = _score_for(predicted_scores, preferred)
        other_score = _score_for(predicted_scores, other)
        if preferred_score is None or other_score is None:
            missing_pairs += 1
        elif preferred_score > other_score:
            preferred_wins += 1
        elif preferred_score == other_score:
            ties += 1

    evaluated_pairs = len(preferences) - missing_pairs
    accuracy = (
        (preferred_wins + 0.5 * ties) / evaluated_pairs
        if evaluated_pairs
        else None
    )
    return {
        "accuracy": accuracy,
        "preferred_wins": preferred_wins,
        "ties": ties,
        "evaluated_pairs": evaluated_pairs,
        "missing_pairs": missing_pairs,
        "total_pairs": len(preferences),
    }


def primary_pick_accuracy(
    moment_labels: Sequence[tuple[Sequence[Hashable], Sequence[Hashable]]],
    predicted_scores: Mapping[Hashable, float | None],
) -> dict[str, int | float | None]:
    fractional_hits = 0.0
    evaluated_moments = 0
    missing_moments = 0
    for candidates, primary_ids in moment_labels:
        candidate_ids = list(candidates)
        primary = set(primary_ids)
        if not candidate_ids or not primary or len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError("Each moment needs unique candidates and at least one primary image")
        if not primary.issubset(candidate_ids):
            raise ValueError("Primary images must be candidates in their moment")

        scores = [_score_for(predicted_scores, image_id) for image_id in candidate_ids]
        if any(score is None for score in scores):
            missing_moments += 1
            continue

        top_score = max(score for score in scores if score is not None)
        top_ids = {
            image_id
            for image_id, score in zip(candidate_ids, scores)
            if score == top_score
        }
        fractional_hits += len(top_ids & primary) / len(top_ids)
        evaluated_moments += 1

    accuracy = fractional_hits / evaluated_moments if evaluated_moments else None
    return {
        "accuracy": accuracy,
        "fractional_hits": fractional_hits,
        "evaluated_moments": evaluated_moments,
        "missing_moments": missing_moments,
        "total_moments": len(moment_labels),
    }


class EvaluationHarness:
    def run_labelled_folder(
        self,
        folder: str | Path,
        labels_path: str | Path,
        *,
        predicted_groups: Sequence[Sequence[str]] | None = None,
        selected_album: Sequence[str] | None = None,
        similarities: Mapping[tuple[str, str], float] | None = None,
        predicted_scores: Mapping[str, float | None] | None = None,
    ) -> dict[str, object]:
        root = Path(folder).expanduser().resolve()
        labels_file = Path(labels_path).expanduser().resolve()
        labels = json.loads(labels_file.read_text(encoding="utf-8"))
        truth_groups = [[str(path) for path in group] for group in labels.get("clusters", [])]
        labelled_paths = {path for group in truth_groups for path in group}
        preferences = [
            (str(item["preferred"]), str(item["other"]))
            for item in labels.get("preferences", [])
        ]
        labelled_paths.update(path for pair in preferences for path in pair)
        primary_picks = [
            (
                [str(path) for path in item["candidates"]],
                [str(path) for path in item["primary"]],
            )
            for item in labels.get("primary_picks", [])
        ]
        labelled_paths.update(path for candidates, _ in primary_picks for path in candidates)
        labelled_paths.update(path for _, primary in primary_picks for path in primary)
        missing: list[str] = []
        for path in sorted(labelled_paths):
            candidate = (root / path).resolve()
            if not candidate.is_relative_to(root) or not candidate.is_file():
                missing.append(path)
        report: dict[str, object] = {
            "labelled_images": len(labelled_paths),
            "missing_images": missing,
            "benchmark_claim": None,
            "clustering": None,
            "album_redundancy": None,
            "pairwise_ranking": None,
            "primary_pick": None,
        }
        if predicted_groups is not None:
            report["clustering"] = pairwise_clustering_f1(truth_groups, predicted_groups)
        if selected_album is not None:
            report["album_redundancy"] = album_redundancy(selected_album, similarities or {})
        if predicted_scores is not None and preferences:
            report["pairwise_ranking"] = pairwise_ranking_accuracy(preferences, predicted_scores)
        if predicted_scores is not None and primary_picks:
            report["primary_pick"] = primary_pick_accuracy(primary_picks, predicted_scores)
        return report


__all__ = [
    "EvaluationHarness",
    "album_redundancy",
    "pairwise_clustering_f1",
    "pairwise_ranking_accuracy",
    "primary_pick_accuracy",
]