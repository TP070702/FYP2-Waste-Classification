"""Retraining readiness, worker lifecycle, progress, and cancellation feature."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from flask import Blueprint, current_app, flash, jsonify, redirect, request, url_for
from werkzeug.serving import WSGIRequestHandler

from config import (
    BASE_DIR,
    DATABASE_PATH,
    DATASET_DIR,
    DEFAULT_RETRAINING_THRESHOLD,
    RETRAINING_BATCH_SIZE,
    RETRAINING_DEVICE,
    RETRAINING_EPOCHS,
    RETRAINING_IMAGE_SIZE,
    RETRAINING_PATIENCE,
    RETRAINING_WORKERS,
    WASTE_CLASSES,
)
from features.model_versions import (
    model_version_name,
    next_model_path,
    relative_project_path,
)
from features.shared import get_state
from services.database import (
    create_notification,
    create_notification_once,
    finish_retraining_log,
    get_retraining_thresholds,
    get_unused_retraining_feedback_items,
    insert_model_version,
    insert_retraining_log,
    mark_feedback_used_for_retraining,
    mark_notifications_read_by_type,
)
from services.retraining import (
    check_retraining_ready,
    label_for_display,
    prepare_retraining_dataset,
)


retraining_bp = Blueprint("retraining", __name__)


def python_supports_cuda(executable: str) -> bool:
    """Return whether a Python runtime can run Ultralytics with CUDA."""
    try:
        result = subprocess.run(
            [
                executable,
                "-c",
                (
                    "import importlib.util, torch; "
                    "raise SystemExit(0 if torch.cuda.is_available() "
                    "and importlib.util.find_spec('ultralytics') else 1)"
                ),
            ],
            cwd=BASE_DIR,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0


def resolve_retraining_python(device: str) -> str:
    """Choose a CUDA-capable Python runtime for the retraining worker."""
    configured_python = os.environ.get("RETRAINING_PYTHON", "").strip()
    if device.lower() == "cpu":
        return configured_python or sys.executable

    candidates: list[str] = []
    if configured_python:
        candidates.append(configured_python)
    candidates.append(sys.executable)

    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        python_root = Path(local_app_data) / "Programs" / "Python"
        if python_root.exists():
            candidates.extend(str(path) for path in python_root.glob("Python*/python.exe"))

    checked: set[str] = set()
    for candidate in candidates:
        normalized = str(Path(candidate).resolve())
        if normalized.lower() in checked or not Path(normalized).is_file():
            continue
        checked.add(normalized.lower())
        if python_supports_cuda(normalized):
            return normalized

    print(
        "[Retraining] WARNING: no CUDA-capable Python runtime was found. "
        f"Falling back to {sys.executable}.",
        flush=True,
    )
    return sys.executable


class QuietProgressRequestHandler(WSGIRequestHandler):
    """Hide only the high-frequency retraining progress access log."""

    def log_request(self, code: str | int = "-", size: str | int = "-") -> None:
        if self.path.partition("?")[0] == "/retraining-progress":
            return
        super().log_request(code, size)


def read_retraining_progress(progress_file: Path | None) -> dict:
    if not progress_file or not progress_file.exists():
        return {
            "status": "starting",
            "stage": "Preparing retraining job",
            "percent": 0,
            "message": "Waiting for the worker process to report progress.",
        }
    try:
        return json.loads(progress_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {
            "status": "running",
            "stage": "Retraining",
            "percent": 0,
            "message": "Progress file is not ready yet.",
        }


def retraining_job_snapshot() -> dict:
    state = get_state()
    with state.retraining_lock:
        job = dict(state.active_retraining_job)
    if not job:
        return {"active": False, "running": False, "percent": 0}

    process = job.get("process")
    running = bool(process and getattr(process, "poll")() is None)
    progress = read_retraining_progress(job.get("progress_file"))  # type: ignore[arg-type]
    progress.update(
        {
            "active": True,
            "running": running,
            "job_id": job.get("job_id"),
            "feedback_image_count": job.get("feedback_image_count", 0),
            "can_cancel": running,
        }
    )
    if job.get("final_status"):
        progress["status"] = job["final_status"]
        progress["message"] = job.get("final_message", progress.get("message", ""))
        progress["percent"] = 100
    return progress


def retraining_is_running() -> bool:
    state = get_state()
    with state.retraining_lock:
        process = state.active_retraining_job.get("process")
    return bool(process and getattr(process, "poll")() is None)


def current_retraining_thresholds() -> dict[str, int]:
    return get_retraining_thresholds(
        DATABASE_PATH,
        WASTE_CLASSES,
        default=DEFAULT_RETRAINING_THRESHOLD,
    )


def current_retraining_status() -> dict:
    return check_retraining_ready(
        DATABASE_PATH,
        WASTE_CLASSES,
        current_retraining_thresholds(),
    )


def notify_if_retraining_ready() -> dict:
    status = current_retraining_status()
    if status["ready"]:
        create_notification_once(
            DATABASE_PATH,
            title="Retraining is ready",
            message="Each waste class has reached its retraining threshold.",
            event_type="threshold_ready",
        )
    return status


def monitor_retraining_job(job_id: str, app) -> None:
    """Finalize database and model state when the worker process exits."""
    with app.app_context():
        state = get_state()
        with state.retraining_lock:
            job = dict(state.active_retraining_job)
        if job.get("job_id") != job_id:
            return

        process = job["process"]
        return_code = getattr(process, "wait")()
        progress = read_retraining_progress(job.get("progress_file"))  # type: ignore[arg-type]
        output_model = Path(str(job["output_model"]))
        cancelled = bool(job.get("cancel_requested"))
        end_time = datetime.now().isoformat(timespec="seconds")

        if cancelled:
            final_status = "cancelled"
            final_message = "Retraining was cancelled. Feedback images remain available."
            finish_retraining_log(
                DATABASE_PATH,
                int(job["log_id"]),
                end_time=end_time,
                status=final_status,
                message=final_message,
            )
            create_notification(
                DATABASE_PATH,
                title="Retraining cancelled",
                message=final_message,
                event_type="retraining_cancelled",
            )
        elif return_code == 0 and output_model.exists():
            final_status = "completed"
            final_message = "Retraining completed and the new model is active."
            relative_output_path = relative_project_path(output_model)
            insert_model_version(
                DATABASE_PATH,
                model_path=relative_output_path,
                version_name=model_version_name(output_model),
                training_status="completed",
                is_active=True,
            )
            finish_retraining_log(
                DATABASE_PATH,
                int(job["log_id"]),
                end_time=end_time,
                status=final_status,
                model_output_path=relative_output_path,
                message=final_message,
            )
            mark_feedback_used_for_retraining(
                DATABASE_PATH, list(job["feedback_ids"])  # type: ignore[arg-type]
            )
            mark_notifications_read_by_type(DATABASE_PATH, "threshold_ready")
            app.config["MODEL_PATH"] = output_model
            state.classifier.set_model_path(output_model)
            create_notification(
                DATABASE_PATH,
                title="Retraining completed",
                message=final_message,
                event_type="retraining_completed",
            )
        else:
            final_status = "failed"
            final_message = str(
                progress.get("message")
                or "Retraining failed before a model was produced."
            )
            finish_retraining_log(
                DATABASE_PATH,
                int(job["log_id"]),
                end_time=end_time,
                status=final_status,
                message=final_message,
            )
            create_notification(
                DATABASE_PATH,
                title="Retraining failed",
                message=final_message,
                event_type="retraining_failed",
            )

        with state.retraining_lock:
            if state.active_retraining_job.get("job_id") == job_id:
                state.active_retraining_job["process"] = None
                state.active_retraining_job["final_status"] = final_status
                state.active_retraining_job["final_message"] = final_message
                state.active_retraining_job["finished_at"] = end_time


@retraining_bp.get("/retraining-status")
def retraining_status_api():
    return jsonify(current_retraining_status())


@retraining_bp.get("/retraining-progress")
def retraining_progress_api():
    snapshot = retraining_job_snapshot()
    snapshot["readiness"] = current_retraining_status()
    return jsonify(snapshot)


@retraining_bp.post("/retrain")
def retrain():
    state = get_state()
    start_time = datetime.now().isoformat(timespec="seconds")
    with state.retraining_lock:
        existing_process = state.active_retraining_job.get("process")
        if existing_process and getattr(existing_process, "poll")() is None:
            message = "Retraining is already running."
            if request.headers.get("X-Requested-With") == "fetch":
                return jsonify({"ok": False, "error": message}), 409
            flash(message)
            return redirect(url_for("settings"))
        if state.active_retraining_job.get("final_status"):
            state.active_retraining_job.clear()

    status = current_retraining_status()
    feedback_items = get_unused_retraining_feedback_items(DATABASE_PATH)
    feedback_ids = [int(item["id"]) for item in feedback_items]
    if not status["ready"]:
        missing_text = ", ".join(
            f"{label_for_display(class_name)} needs {missing_count} more"
            for class_name, missing_count in status["missing"].items()
            if missing_count > 0
        )
        insert_retraining_log(
            DATABASE_PATH,
            start_time=start_time,
            status="not_ready",
            feedback_image_count=len(feedback_ids),
            message=missing_text or "More verified images are required.",
        )
        create_notification(
            DATABASE_PATH,
            title="Retraining not ready",
            message=missing_text or "More verified images are required.",
            event_type="retraining_not_ready",
        )
        if request.headers.get("X-Requested-With") == "fetch":
            return jsonify(
                {"ok": False, "error": f"Retraining is not ready. {missing_text}"}
            ), 400
        flash(f"Retraining is not ready. {missing_text}")
        return redirect(url_for("settings"))

    job_id = f"{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}"
    job_dir = BASE_DIR / "runs" / "retraining_jobs" / job_id
    progress_file = job_dir / "progress.json"
    prepared = prepare_retraining_dataset(
        base_dir=BASE_DIR,
        original_dataset_dir=DATASET_DIR,
        job_dir=job_dir,
        feedback_items=feedback_items,
        class_names=WASTE_CLASSES,
    )
    prepared_counts = prepared["class_counts"]
    missing_after_prepare = {
        class_name: max(
            int(status["thresholds"][class_name])
            - int(prepared_counts[class_name]),
            0,
        )
        for class_name in WASTE_CLASSES
    }
    if any(value > 0 for value in missing_after_prepare.values()):
        missing_text = ", ".join(
            f"{label_for_display(class_name)} needs {missing_count} more usable images"
            for class_name, missing_count in missing_after_prepare.items()
            if missing_count > 0
        )
        if request.headers.get("X-Requested-With") == "fetch":
            return jsonify({"ok": False, "error": missing_text}), 400
        flash(missing_text)
        return redirect(url_for("settings"))

    log_id = insert_retraining_log(
        DATABASE_PATH,
        start_time=start_time,
        status="started",
        feedback_image_count=int(prepared["image_count"]),
        message=(
            f"Manual YOLO retraining started with {prepared['original_train_count']} "
            f"original training images, {prepared['image_count']} verified feedback "
            f"images, and {prepared['original_val_count']} original validation images."
        ),
    )
    create_notification(
        DATABASE_PATH,
        title="Retraining started",
        message=(
            f"Retraining started with {prepared['original_train_count']} original "
            f"training images and {prepared['image_count']} verified feedback images."
        ),
        event_type="retraining_started",
    )

    output_model_path = next_model_path()
    command = [
        state.retraining_python,
        "-u",
        "-m",
        "services.retrain_worker",
        "--active-model",
        str(Path(current_app.config["MODEL_PATH"]).resolve()),
        "--dataset-dir",
        str(prepared["dataset_dir"]),
        "--expected-original-train",
        str(prepared["original_train_count"]),
        "--expected-original-val",
        str(prepared["original_val_count"]),
        "--expected-feedback",
        str(prepared["image_count"]),
        "--output-model",
        str(output_model_path),
        "--progress-file",
        str(progress_file),
        "--run-dir",
        str(job_dir / "ultralytics"),
        "--epochs",
        str(RETRAINING_EPOCHS),
        "--imgsz",
        str(RETRAINING_IMAGE_SIZE),
        "--batch",
        str(RETRAINING_BATCH_SIZE),
        "--device",
        RETRAINING_DEVICE,
        "--workers",
        str(RETRAINING_WORKERS),
        "--patience",
        str(RETRAINING_PATIENCE),
    ]

    job_dir.mkdir(parents=True, exist_ok=True)
    print(
        "[Retraining] launching worker with "
        f"python={state.retraining_python}, device={RETRAINING_DEVICE}",
        flush=True,
    )
    try:
        process = subprocess.Popen(command, cwd=BASE_DIR, text=True)
    except OSError as error:
        finish_retraining_log(
            DATABASE_PATH,
            log_id,
            end_time=datetime.now().isoformat(timespec="seconds"),
            status="failed",
            message=f"Could not start retraining worker: {error}",
        )
        create_notification(
            DATABASE_PATH,
            title="Retraining failed",
            message=f"Could not start retraining worker: {error}",
            event_type="retraining_failed",
        )
        if request.headers.get("X-Requested-With") == "fetch":
            return jsonify(
                {"ok": False, "error": f"Could not start retraining worker: {error}"}
            ), 500
        flash(f"Could not start retraining worker: {error}")
        return redirect(url_for("settings"))

    with state.retraining_lock:
        state.active_retraining_job.update(
            {
                "job_id": job_id,
                "process": process,
                "log_id": log_id,
                "progress_file": progress_file,
                "job_dir": job_dir,
                "output_model": output_model_path,
                "feedback_ids": list(prepared["used_feedback_ids"]),
                "feedback_image_count": int(prepared["image_count"]),
                "cancel_requested": False,
            }
        )

    app = current_app._get_current_object()
    threading.Thread(
        target=monitor_retraining_job, args=(job_id, app), daemon=True
    ).start()
    if request.headers.get("X-Requested-With") == "fetch":
        return jsonify({"ok": True, "job": retraining_job_snapshot()})
    flash("Retraining started. The system will be unavailable until it finishes.")
    return redirect(url_for("settings"))


@retraining_bp.post("/retrain/cancel")
def cancel_retrain():
    state = get_state()
    with state.retraining_lock:
        process = state.active_retraining_job.get("process")
        if not process or getattr(process, "poll")() is not None:
            return jsonify(
                {"ok": False, "error": "No retraining job is running."}
            ), 404
        state.active_retraining_job["cancel_requested"] = True

    getattr(process, "terminate")()
    return jsonify({"ok": True, "message": "Retraining cancellation requested."})
