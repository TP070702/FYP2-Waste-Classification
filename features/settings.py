"""Application settings, developer mode, thresholds, and health feature."""

from __future__ import annotations

from pathlib import Path

from flask import Blueprint, current_app, flash, redirect, render_template, request, url_for

from config import (
    DATABASE_PATH,
    DEFAULT_RETRAINING_THRESHOLD,
    DEVELOPER_MODE_SETTING,
    RETRAIN_DATASET_DIR,
    WASTE_CLASSES,
)
from features.retraining import (
    current_retraining_status,
    current_retraining_thresholds,
    notify_if_retraining_ready,
    retraining_is_running,
    retraining_job_snapshot,
)
from features.shared import get_state
from services.database import (
    database_is_connected,
    get_class_accuracy_estimates,
    get_model_versions,
    get_retraining_logs,
    get_setting,
    set_retraining_thresholds,
    set_setting,
)


settings_bp = Blueprint("settings", __name__)


def developer_mode_enabled() -> bool:
    return get_setting(DATABASE_PATH, DEVELOPER_MODE_SETTING, "0") == "1"


def system_health_status() -> dict:
    thresholds = current_retraining_thresholds()
    retraining_status = current_retraining_status()
    dataset_ready = all(
        (RETRAIN_DATASET_DIR / class_name).exists() for class_name in WASTE_CLASSES
    )
    try:
        camera_status = get_state().camera.status()
    except Exception:
        camera_status = {"available": False}
    return {
        "model_loaded": Path(current_app.config["MODEL_PATH"]).exists(),
        "database_connected": database_is_connected(DATABASE_PATH),
        "camera_ready": bool(camera_status.get("available")),
        "retraining_dataset_ready": dataset_ready,
        "retraining_ready": retraining_status["ready"],
        "retraining_in_progress": retraining_is_running(),
        "thresholds": thresholds,
    }


@settings_bp.get("/settings")
def settings():
    retraining_job = retraining_job_snapshot()
    if not developer_mode_enabled():
        return render_template(
            "settings.html",
            retraining_job=retraining_job,
        )

    thresholds = current_retraining_thresholds()
    threshold_mode = get_setting(DATABASE_PATH, "threshold_mode", "global")
    global_threshold = (
        max(thresholds.values()) if thresholds else DEFAULT_RETRAINING_THRESHOLD
    )
    retraining_status = current_retraining_status()
    model_versions = get_model_versions(DATABASE_PATH)
    return render_template(
        "settings.html",
        model_path=current_app.config["MODEL_PATH"],
        waste_classes=WASTE_CLASSES,
        thresholds=thresholds,
        threshold_mode=threshold_mode,
        global_threshold=global_threshold,
        retraining_status=retraining_status,
        model_versions=model_versions,
        retraining_logs=get_retraining_logs(DATABASE_PATH),
        accuracy_estimates=get_class_accuracy_estimates(DATABASE_PATH, WASTE_CLASSES),
        system_health=system_health_status(),
        retraining_job=retraining_job,
    )


@settings_bp.post("/settings/developer-mode")
def update_developer_mode():
    enabled = request.form.get("developer_mode") == "1"
    if retraining_is_running() and not enabled:
        flash("Developer Mode cannot be disabled while retraining is in progress.")
        return redirect(url_for("settings"))

    set_setting(DATABASE_PATH, DEVELOPER_MODE_SETTING, "1" if enabled else "0")
    flash("Developer Mode enabled." if enabled else "Operator Mode enabled.")
    return redirect(url_for("settings"))


@settings_bp.post("/settings/retraining-thresholds")
def update_retraining_thresholds():
    def parse_threshold(field_name: str, default: int) -> int:
        try:
            return max(1, int(request.form.get(field_name, default)))
        except (TypeError, ValueError):
            return default

    threshold_mode = request.form.get("threshold_mode", "global")
    if threshold_mode not in {"global", "individual"}:
        threshold_mode = "global"

    if threshold_mode == "global":
        global_threshold = parse_threshold(
            "global_threshold", DEFAULT_RETRAINING_THRESHOLD
        )
        thresholds = {class_name: global_threshold for class_name in WASTE_CLASSES}
    else:
        thresholds = {
            class_name: parse_threshold(
                f"threshold_{class_name}", DEFAULT_RETRAINING_THRESHOLD
            )
            for class_name in WASTE_CLASSES
        }

    set_setting(DATABASE_PATH, "threshold_mode", threshold_mode)
    set_retraining_thresholds(DATABASE_PATH, thresholds)
    status = notify_if_retraining_ready()
    if status["ready"]:
        flash("Retraining threshold saved. Retraining is ready.")
    else:
        flash("Retraining threshold saved.")
    return redirect(url_for("settings"))
