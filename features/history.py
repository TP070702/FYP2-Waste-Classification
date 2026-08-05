"""Detection history, filtering, deletion, and stored-image access."""

from __future__ import annotations

from pathlib import Path

from flask import (
    Blueprint,
    current_app,
    flash,
    redirect,
    render_template,
    request,
    send_from_directory,
    url_for,
)

from config import (
    BASE_DIR,
    CAMERA_DIR,
    DATABASE_PATH,
    FEEDBACK_DIR,
    RETRAIN_DATASET_DIR,
    UPLOAD_DIR,
    WASTE_CLASSES,
)
from features.shared import decorate_detections, get_state
from services.database import (
    delete_detection,
    get_all_detections,
    get_class_accuracy_estimates,
    get_detection,
    get_feedback_for_detection,
    get_feedback_lookup,
)


history_bp = Blueprint("history", __name__)


def resolve_stored_image_path(image_path: str) -> Path | None:
    """Resolve an image only when it remains inside the project image store."""
    candidate = (BASE_DIR / image_path).resolve()
    images_root = (BASE_DIR / "images").resolve()
    if candidate == images_root or images_root not in candidate.parents:
        return None
    return candidate


@history_bp.get("/history")
def history():
    filters = {
        "source": request.args.get("source", ""),
        "class": request.args.get("class", ""),
        "feedback": request.args.get("feedback", ""),
        "date_from": request.args.get("date_from", ""),
        "date_to": request.args.get("date_to", ""),
        "review": request.args.get("review", ""),
    }
    needs_review = True if filters["review"] == "needs_review" else None
    feedback_lookup = get_feedback_lookup(DATABASE_PATH)
    threshold = get_state().rl_support.confidence_threshold
    detections = decorate_detections(
        get_all_detections(
            DATABASE_PATH,
            source=filters["source"] or None,
            predicted_class=filters["class"] or None,
            feedback_status=filters["feedback"] or None,
            date_from=filters["date_from"] or None,
            date_to=filters["date_to"] or None,
            needs_review=needs_review,
        ),
        feedback_lookup,
        confidence_threshold=threshold,
    )
    return render_template(
        "history.html",
        model_path=current_app.config["MODEL_PATH"],
        detections=detections,
        waste_classes=WASTE_CLASSES,
        rl_threshold=threshold,
        filters=filters,
        accuracy_estimates=get_class_accuracy_estimates(DATABASE_PATH, WASTE_CLASSES),
    )


@history_bp.post("/detections/<int:detection_id>/delete")
def delete_detection_record(detection_id: int):
    detection = get_detection(DATABASE_PATH, detection_id)
    if detection is None:
        flash("Detection record was not found.")
        return redirect(request.form.get("next") or url_for("history"))

    image_path = resolve_stored_image_path(detection["image_path"])
    if image_path and image_path.exists():
        image_path.unlink()

    feedback = get_feedback_for_detection(DATABASE_PATH, detection_id)
    if feedback and feedback.get("retrain_image_path"):
        retrain_image_path = (BASE_DIR / feedback["retrain_image_path"]).resolve()
        retrain_root = RETRAIN_DATASET_DIR.resolve()
        if retrain_image_path.exists() and retrain_root in retrain_image_path.parents:
            retrain_image_path.unlink()

    delete_detection(DATABASE_PATH, detection_id)
    flash(f"Deleted detection #{detection_id} and its stored image.")
    return redirect(request.form.get("next") or url_for("history"))


@history_bp.get("/images/<source>/<filename>")
def serve_image(source: str, filename: str):
    if source not in {"upload", "camera", "feedback"}:
        flash("Unknown image folder.")
        return redirect(url_for("index"))

    folder = {
        "upload": UPLOAD_DIR,
        "camera": CAMERA_DIR,
        "feedback": FEEDBACK_DIR,
    }[source]
    return send_from_directory(folder, filename)
