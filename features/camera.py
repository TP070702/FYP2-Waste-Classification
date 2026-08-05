"""Live camera streaming, capture, and classification feature."""

from __future__ import annotations

from datetime import datetime
from uuid import uuid4

from flask import (
    Blueprint,
    Response,
    current_app,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    url_for,
)

from config import CAMERA_DIR, WASTE_CLASSES
from features.classification import classify_and_store
from features.shared import get_state
from services.model_service import ModelLoadError


camera_bp = Blueprint("camera", __name__)


@camera_bp.get("/camera")
def camera_mode():
    return render_template(
        "camera.html",
        model_path=current_app.config["MODEL_PATH"],
        waste_classes=WASTE_CLASSES,
    )


@camera_bp.get("/camera/feed")
def camera_feed():
    return Response(
        get_state().camera.generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@camera_bp.post("/camera/capture")
def capture_camera_image():
    capture = get_state().camera.capture_image(CAMERA_DIR)
    if capture is None:
        flash("Camera is not available. Connect a webcam or check camera permissions.")
        return redirect(url_for("camera_mode"))

    try:
        result = classify_and_store(capture.image_path, "camera")
    except ModelLoadError as error:
        flash(str(error))
        return redirect(url_for("camera_mode"))

    flash(
        f"Camera image classified as {result['class_name']} "
        f"({result['confidence'] * 100:.2f}% confidence)."
    )
    return redirect(url_for("camera_mode"))


@camera_bp.post("/camera/auto-check")
def camera_auto_check():
    return jsonify(
        {
            "captured": False,
            "available": False,
            "message": "Browser camera mode handles automatic capture.",
        }
    )


@camera_bp.post("/camera/browser-capture")
def browser_camera_capture():
    uploaded_file = request.files.get("image")
    if not uploaded_file:
        return jsonify({"ok": False, "error": "No camera image received."}), 400

    image_name = (
        f"browser_camera_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}.jpg"
    )
    image_path = CAMERA_DIR / image_name
    uploaded_file.save(image_path)

    try:
        result = classify_and_store(image_path, "camera")
    except ModelLoadError as error:
        return jsonify({"ok": False, "error": str(error)}), 500

    return jsonify(
        {
            "ok": True,
            "result": {
                "id": result["id"],
                "class_name": result["class_name"],
                "display_class": result["display_class"],
                "class_icon": result["class_icon"],
                "confidence": round(result["confidence"], 4),
                "image_url": result["image_url"],
                "decision_source": result["decision_source"],
                "needs_review": result["needs_review"],
                "class_probabilities": result["class_probabilities"],
                "confidence_explanation": result["confidence_explanation"],
            },
        }
    )
