"""Application-wide access guards and template context."""

from flask import Flask, flash, redirect, request, url_for

from config import DATABASE_PATH
from features.retraining import retraining_is_running
from features.settings import developer_mode_enabled
from features.shared import class_icon
from services.database import get_review_queue_count, get_unread_notification_count
from services.retraining import label_for_display


def _endpoint_name() -> str:
    return (request.endpoint or "").rsplit(".", 1)[-1]


def register_hooks(app: Flask) -> None:
    """Register guards and template variables shared by all features."""

    @app.before_request
    def keep_system_unavailable_during_retraining():
        if not retraining_is_running():
            return None
        allowed_endpoints = {
            "static",
            "settings",
            "retraining_progress_api",
            "cancel_retrain",
            "notifications",
            "read_notifications",
        }
        if _endpoint_name() in allowed_endpoints:
            return None
        return redirect(url_for("settings"))

    @app.before_request
    def require_developer_mode_for_developer_tools():
        developer_endpoints = {
            "upload_mode",
            "upload_image",
            "review_queue",
            "update_retraining_thresholds",
            "retraining_status_api",
            "retraining_progress_api",
            "retrain",
            "cancel_retrain",
            "activate_model",
            "notifications",
            "read_notifications",
        }
        if _endpoint_name() not in developer_endpoints or developer_mode_enabled():
            return None
        flash("Enable Developer Mode to access testing and administration tools.")
        return redirect(url_for("settings"))

    @app.context_processor
    def inject_navigation_state():
        developer_mode = developer_mode_enabled()
        return {
            "developer_mode": developer_mode,
            "unread_notification_count": (
                get_unread_notification_count(DATABASE_PATH) if developer_mode else 0
            ),
            "review_queue_count": (
                get_review_queue_count(DATABASE_PATH) if developer_mode else 0
            ),
            "label_for_display": label_for_display,
            "class_icon": class_icon,
        }
