"""Prediction feedback collection and retraining-image preparation feature."""

from __future__ import annotations

from flask import Blueprint, flash, jsonify, redirect, request, url_for

from config import BASE_DIR, DATABASE_PATH, RETRAIN_DATASET_DIR, WASTE_CLASSES
from features.retraining import notify_if_retraining_ready
from services.database import get_detection, insert_feedback
from services.retraining import copy_detection_for_retraining


feedback_bp = Blueprint("feedback", __name__)


def save_feedback_for_detection(
    *,
    detection: dict,
    feedback_type: str,
    correct_label: str | None = None,
) -> tuple[int, str, dict]:
    """Validate and store feedback for one detection."""
    if feedback_type == "correct":
        reward = 1
        resolved_label = detection["predicted_class"]
    elif feedback_type == "wrong":
        reward = -1
        resolved_label = correct_label or ""
        if resolved_label not in WASTE_CLASSES:
            raise ValueError("Please select the correct waste class.")
    else:
        raise ValueError("Unknown feedback option.")

    if resolved_label not in WASTE_CLASSES:
        raise ValueError("This prediction cannot be used for retraining.")

    retrain_image_path = copy_detection_for_retraining(
        base_dir=BASE_DIR,
        retrain_dataset_dir=RETRAIN_DATASET_DIR,
        detection=detection,
        correct_label=resolved_label,
    )
    insert_feedback(
        DATABASE_PATH,
        detection_id=int(detection["id"]),
        predicted_class=detection["predicted_class"],
        correct_label=resolved_label,
        reward=reward,
        retrain_image_path=retrain_image_path,
    )
    status = notify_if_retraining_ready()
    return reward, resolved_label, status


@feedback_bp.post("/feedback")
def submit_feedback_generic():
    data = request.get_json(silent=True) if request.is_json else request.form
    data = data or {}
    try:
        detection_id = int(data.get("detection_id", 0))
    except (TypeError, ValueError):
        detection_id = 0
    detection = get_detection(DATABASE_PATH, detection_id)
    if detection is None:
        if request.is_json:
            return jsonify(
                {"ok": False, "error": "Detection record was not found."}
            ), 404
        flash("Detection record was not found.")
        return redirect(request.form.get("next") or url_for("history"))

    try:
        reward, correct_label, retraining_status = save_feedback_for_detection(
            detection=detection,
            feedback_type=data.get("feedback_type", ""),
            correct_label=data.get("correct_label"),
        )
    except ValueError as error:
        if request.is_json:
            return jsonify({"ok": False, "error": str(error)}), 400
        flash(str(error))
        return redirect(request.form.get("next") or url_for("history"))

    if request.is_json:
        return jsonify(
            {
                "ok": True,
                "reward": reward,
                "correct_label": correct_label,
                "retraining_status": retraining_status,
                "toast_message": "Feedback saved.",
            }
        )
    flash(f"Saved feedback for detection #{detection_id}.")
    return redirect(request.form.get("next") or url_for("history"))


@feedback_bp.post("/detections/<int:detection_id>/feedback")
def submit_feedback(detection_id: int):
    detection = get_detection(DATABASE_PATH, detection_id)
    if detection is None:
        flash("Detection record was not found.")
        return redirect(request.form.get("next") or url_for("history"))

    try:
        save_feedback_for_detection(
            detection=detection,
            feedback_type=request.form.get("feedback_type", ""),
            correct_label=request.form.get("correct_label"),
        )
    except ValueError as error:
        flash(str(error))
        return redirect(request.form.get("next") or url_for("history"))
    flash(f"Saved feedback for detection #{detection_id}.")
    return redirect(request.form.get("next") or url_for("history"))


@feedback_bp.post("/detections/<int:detection_id>/feedback-json")
def submit_feedback_json(detection_id: int):
    detection = get_detection(DATABASE_PATH, detection_id)
    if detection is None:
        return jsonify(
            {"ok": False, "error": "Detection record was not found."}
        ), 404

    data = request.get_json(silent=True) or {}
    try:
        reward, correct_label, retraining_status = save_feedback_for_detection(
            detection=detection,
            feedback_type=data.get("feedback_type", ""),
            correct_label=data.get("correct_label"),
        )
    except ValueError as error:
        return jsonify({"ok": False, "error": str(error)}), 400

    return jsonify(
        {
            "ok": True,
            "reward": reward,
            "correct_label": correct_label,
            "retraining_status": retraining_status,
            "toast_message": "Feedback saved.",
        }
    )
