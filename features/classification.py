"""Shared classification workflow used by upload and camera features."""

from __future__ import annotations

import json
from pathlib import Path

from flask import url_for

from config import BASE_DIR, DATABASE_PATH
from features.shared import (
    class_icon,
    confidence_explanation,
    get_state,
    probability_rows,
)
from services.database import insert_detection, insert_rl_decision
from services.retraining import label_for_display


def classify_and_store(image_path: Path, source: str) -> dict:
    """Classify an image, apply decision support, and save the result."""
    state = get_state()
    prediction = state.classifier.predict(image_path)
    decision = state.rl_support.decide(
        yolo_class=prediction.class_name,
        yolo_confidence=prediction.confidence,
    )
    needs_review = prediction.confidence < decision.threshold
    detection_id = insert_detection(
        DATABASE_PATH,
        image_path=image_path.relative_to(BASE_DIR).as_posix(),
        source=source,
        predicted_class=decision.final_class,
        confidence=prediction.confidence,
        yolo_predicted_class=prediction.class_name,
        yolo_confidence=prediction.confidence,
        decision_source=decision.decision_source,
        rl_suggested_class=decision.rl_suggested_class,
        needs_review=needs_review,
        class_probabilities_json=json.dumps(prediction.class_probabilities),
    )
    insert_rl_decision(
        DATABASE_PATH,
        detection_id=detection_id,
        yolo_predicted_class=prediction.class_name,
        yolo_confidence=prediction.confidence,
        final_class=decision.final_class,
        decision_source=decision.decision_source,
        confidence_threshold=decision.threshold,
    )
    return {
        "id": detection_id,
        "source": source,
        "image_url": url_for("serve_image", source=source, filename=image_path.name),
        "class_name": decision.final_class,
        "display_class": label_for_display(decision.final_class),
        "class_icon": class_icon(decision.final_class),
        "confidence": prediction.confidence,
        "yolo_class_name": prediction.class_name,
        "decision_source": decision.decision_source,
        "rl_suggested_class": decision.rl_suggested_class,
        "threshold": decision.threshold,
        "needs_review": needs_review,
        "class_probabilities": probability_rows(prediction.class_probabilities),
        "confidence_explanation": confidence_explanation(
            {
                "class_name": decision.final_class,
                "confidence": prediction.confidence,
                "yolo_class_name": prediction.class_name,
                "yolo_confidence": prediction.confidence,
                "decision_source": decision.decision_source,
            },
            decision.threshold,
        ),
    }
