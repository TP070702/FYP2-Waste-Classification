"""Feedback-based decision support for low-confidence classifications."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from services.database import get_global_rl_label_scores, get_rl_label_scores


@dataclass(frozen=True)
class Decision:
    final_class: str
    decision_source: str
    rl_suggested_class: str | None
    threshold: float


class RLDecisionSupport:
    def __init__(self, database_path: Path, *, confidence_threshold: float = 0.75) -> None:
        self.database_path = database_path
        self.confidence_threshold = confidence_threshold

    def decide(self, *, yolo_class: str, yolo_confidence: float) -> Decision:
        if yolo_confidence >= self.confidence_threshold:
            return Decision(
                final_class=yolo_class,
                decision_source="yolo",
                rl_suggested_class=None,
                threshold=self.confidence_threshold,
            )

        suggestion = self._best_label_for(yolo_class)
        if suggestion is None:
            return Decision(
                final_class=yolo_class,
                decision_source="yolo_low_confidence",
                rl_suggested_class=None,
                threshold=self.confidence_threshold,
            )

        return Decision(
            final_class=suggestion,
            decision_source="rl_support",
            rl_suggested_class=suggestion,
            threshold=self.confidence_threshold,
        )

    def _best_label_for(self, yolo_class: str) -> str | None:
        label_scores = get_rl_label_scores(self.database_path, yolo_class)
        if not label_scores:
            label_scores = get_global_rl_label_scores(self.database_path)

        if not label_scores:
            return None

        best = label_scores[0]
        if int(best["score"]) <= 0:
            return None

        return str(best["correct_label"])
