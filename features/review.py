"""Low-confidence manual review queue feature."""

from flask import Blueprint, current_app, render_template

from config import DATABASE_PATH, WASTE_CLASSES
from features.shared import decorate_detections, get_state
from services.database import get_all_detections, get_feedback_lookup


review_bp = Blueprint("review", __name__)


@review_bp.get("/review")
def review_queue():
    feedback_lookup = get_feedback_lookup(DATABASE_PATH)
    threshold = get_state().rl_support.confidence_threshold
    detections = decorate_detections(
        get_all_detections(
            DATABASE_PATH, needs_review=True, feedback_status="none"
        ),
        feedback_lookup,
        confidence_threshold=threshold,
    )
    return render_template(
        "review.html",
        model_path=current_app.config["MODEL_PATH"],
        detections=detections,
        waste_classes=WASTE_CLASSES,
        rl_threshold=threshold,
    )
