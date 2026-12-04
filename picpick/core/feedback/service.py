from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from picpick.database.repositories.compat import apply_decision
from picpick.database.repositories.review import apply_moment_review_label
from picpick.database.writer import SQLiteWriter


class FeedbackService:
    def __init__(self, db_path: str | Path, writer: SQLiteWriter) -> None:
        self.db_path = Path(db_path)
        self.writer = writer

    def set_decision(self, project_id: str, image_id: int, value: int | None) -> None:
        self.writer.submit(apply_decision, self.db_path, project_id, image_id, value).result()

    def set_review_decision(
        self,
        project_id: str,
        image_id: int,
        decision: Literal["pick", "reject", "hold", "undecided"],
    ) -> None:
        self.writer.submit(
            apply_decision,
            self.db_path,
            project_id,
            image_id,
            decision,
        ).result()

    def set_moment_review_label(
        self,
        project_id: str,
        moment_id: int,
        image_id: int,
        label: Literal["primary", "alternative"] | None,
    ) -> dict[str, Any]:
        return self.writer.submit(
            apply_moment_review_label,
            self.db_path,
            project_id,
            moment_id,
            image_id,
            label,
        ).result()


__all__ = ["FeedbackService"]