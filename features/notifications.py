"""Notification board feature."""

from flask import Blueprint, current_app, flash, redirect, render_template, url_for

from config import DATABASE_PATH
from services.database import get_notifications, mark_all_notifications_read


notifications_bp = Blueprint("notifications", __name__)


@notifications_bp.get("/notifications")
def notifications():
    return render_template(
        "notifications.html",
        notifications=get_notifications(DATABASE_PATH),
        model_path=current_app.config["MODEL_PATH"],
    )


@notifications_bp.post("/notifications/read")
def read_notifications():
    mark_all_notifications_read(DATABASE_PATH)
    flash("Notifications marked as read.")
    return redirect(url_for("notifications"))
