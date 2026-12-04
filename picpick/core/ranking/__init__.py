"""Owns Explainable scoring and profile weighting; must not select repetitive frames only."""

from picpick.core.ranking.ranker import Ranker, score_components

__all__ = ["Ranker", "score_components"]
