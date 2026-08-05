"""Shared feature state and presentation helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from flask import current_app, url_for

from config import WASTE_CLASSES
from services.camera_service import CameraService
from services.model_service import WasteClassifier
from services.retraining import label_for_display
from services.rl_service import RLDecisionSupport


@dataclass
class AppState:
    """Long-lived objects shared by the feature Blueprints."""

    classifier: WasteClassifier
    rl_support: RLDecisionSupport
    camera: CameraService
    retraining_lock: Any
    active_retraining_job: dict[str, object]
    retraining_python: str


def get_state() -> AppState:
    """Return state owned by the current Flask application."""
    return cast(AppState, current_app.extensions["smart_waste_state"])


def image_url_for_path(image_path: str) -> str | None:
    path = Path(image_path)
    if len(path.parts) < 3 or path.parts[0] != "images":
        return None
    return url_for("serve_image", source=path.parts[1], filename=path.name)


def class_icon(class_name: str) -> str:
    return {
        "plastic": "PL",
        "metal": "MT",
        "glass": "GL",
        "paper_cardboard": "PC",
        "general": "GW",
    }.get(class_name, "??")


def probability_rows(probabilities: dict[str, float] | None) -> list[dict]:
    probabilities = probabilities or {}
    rows = []
    for class_name in WASTE_CLASSES:
        rows.append(
            {
                "class_name": class_name,
                "display_class": label_for_display(class_name),
                "class_icon": class_icon(class_name),
                "probability": float(probabilities.get(class_name, 0.0)),
            }
        )
    return sorted(rows, key=lambda row: row["probability"], reverse=True)


def parse_probability_rows(raw_json: str | None) -> list[dict]:
    if not raw_json:
        return probability_rows({})
    try:
        probabilities = json.loads(raw_json)
    except json.JSONDecodeError:
        probabilities = {}
    return probability_rows(probabilities)


def confidence_explanation(item: dict, threshold: float) -> dict[str, str]:
    decision_source = item.get("decision_source") or "yolo"
    yolo_class = (
        item.get("yolo_class_name")
        or item.get("yolo_predicted_class")
        or item.get("class_name")
        or item.get("predicted_class")
    )
    final_class = item.get("class_name") or item.get("predicted_class")
    confidence = float(item.get("yolo_confidence") or item.get("confidence") or 0)

    if decision_source == "rl_support":
        return {
            "title": "RL feedback support",
            "detail": (
                f"YOLO predicted {label_for_display(str(yolo_class))} below the "
                f"{threshold:.2f} threshold, so feedback support selected "
                f"{label_for_display(str(final_class))}."
            ),
        }

    if decision_source == "yolo_low_confidence" or confidence < threshold:
        return {
            "title": "YOLO low-confidence prediction",
            "detail": (
                f"YOLO confidence is {confidence * 100:.2f}%, below the "
                f"{threshold * 100:.0f}% review threshold. This record is flagged for admin review."
            ),
        }

    return {
        "title": "YOLO high-confidence prediction",
        "detail": (
            f"YOLO confidence is {confidence * 100:.2f}%, so the model decision was accepted directly."
        ),
    }


def decorate_detections(
    detections: list[dict],
    feedback_lookup: dict[int, dict] | None = None,
    *,
    confidence_threshold: float = 0.75,
) -> list[dict]:
    """Add display fields to detection records without changing stored data."""
    decorated = []
    for detection in detections:
        item = dict(detection)
        item["image_url"] = image_url_for_path(item["image_path"])
        item["feedback"] = (feedback_lookup or {}).get(int(item["id"]))
        item["display_class"] = label_for_display(item["predicted_class"])
        item["class_icon"] = class_icon(item["predicted_class"])
        item["class_probabilities"] = parse_probability_rows(
            item.get("class_probabilities_json")
        )
        item["confidence_explanation"] = confidence_explanation(
            item, confidence_threshold
        )
        decorated.append(item)
    return decorated
