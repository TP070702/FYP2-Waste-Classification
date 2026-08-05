"""Registration for all feature Blueprints."""

from __future__ import annotations

from flask import Flask

from features.camera import camera_bp
from features.feedback import feedback_bp
from features.history import history_bp
from features.hooks import register_hooks
from features.landing import landing_bp
from features.model_versions import model_versions_bp
from features.notifications import notifications_bp
from features.retraining import retraining_bp
from features.review import review_bp
from features.settings import settings_bp
from features.upload import upload_bp


BLUEPRINTS = (
    landing_bp,
    upload_bp,
    camera_bp,
    history_bp,
    feedback_bp,
    review_bp,
    settings_bp,
    retraining_bp,
    model_versions_bp,
    notifications_bp,
)

# Preserve endpoint names used by existing templates and redirects. These rules
# participate in URL generation only; incoming requests use the Blueprint rules.
LEGACY_ENDPOINTS = (
    ("index", "/", ["GET"]),
    ("upload_mode", "/upload", ["GET"]),
    ("upload_image", "/upload", ["POST"]),
    ("camera_mode", "/camera", ["GET"]),
    ("camera_feed", "/camera/feed", ["GET"]),
    ("capture_camera_image", "/camera/capture", ["POST"]),
    ("camera_auto_check", "/camera/auto-check", ["POST"]),
    ("browser_camera_capture", "/camera/browser-capture", ["POST"]),
    ("history", "/history", ["GET"]),
    ("review_queue", "/review", ["GET"]),
    ("settings", "/settings", ["GET"]),
    ("update_developer_mode", "/settings/developer-mode", ["POST"]),
    (
        "update_retraining_thresholds",
        "/settings/retraining-thresholds",
        ["POST"],
    ),
    ("retraining_status_api", "/retraining-status", ["GET"]),
    ("retraining_progress_api", "/retraining-progress", ["GET"]),
    ("retrain", "/retrain", ["POST"]),
    ("cancel_retrain", "/retrain/cancel", ["POST"]),
    (
        "activate_model",
        "/model-versions/<int:model_version_id>/activate",
        ["POST"],
    ),
    ("notifications", "/notifications", ["GET"]),
    ("read_notifications", "/notifications/read", ["POST"]),
    ("submit_feedback_generic", "/feedback", ["POST"]),
    (
        "submit_feedback",
        "/detections/<int:detection_id>/feedback",
        ["POST"],
    ),
    (
        "submit_feedback_json",
        "/detections/<int:detection_id>/feedback-json",
        ["POST"],
    ),
    (
        "delete_detection_record",
        "/detections/<int:detection_id>/delete",
        ["POST"],
    ),
    ("serve_image", "/images/<source>/<filename>", ["GET"]),
)


def register_features(app: Flask) -> None:
    """Register all feature routes and application-wide hooks."""
    for blueprint in BLUEPRINTS:
        app.register_blueprint(blueprint)

    for endpoint, rule, methods in LEGACY_ENDPOINTS:
        app.add_url_rule(
            rule,
            endpoint=endpoint,
            methods=methods,
            build_only=True,
        )

    register_hooks(app)
