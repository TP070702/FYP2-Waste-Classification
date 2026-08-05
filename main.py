"""Application entry point for the Smart Waste Classification System."""

from __future__ import annotations

import os
import threading

from flask import Flask

from config import (
    DATABASE_PATH,
    DEVELOPER_MODE_SETTING,
    RETRAIN_DATASET_DIR,
    RETRAINING_DEVICE,
    ULTRALYTICS_CONFIG_DIR,
    WASTE_CLASSES,
    configure_app,
    ensure_application_directories,
)
from features import register_features
from features.model_versions import initialize_model_versions
from features.retraining import QuietProgressRequestHandler, resolve_retraining_python
from features.shared import AppState
from services.camera_service import CameraService
from services.database import (
    get_setting,
    init_db,
    refresh_detection_review_flags,
    set_setting,
)
from services.model_service import WasteClassifier
from services.retraining import ensure_retraining_dataset_dirs
from services.rl_service import RLDecisionSupport


def create_app() -> Flask:
    """Create, initialize, and assemble the Flask application."""
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ULTRALYTICS_CONFIG_DIR))

    app = Flask(__name__)
    configure_app(app)
    ensure_application_directories()

    init_db(DATABASE_PATH)
    if get_setting(DATABASE_PATH, DEVELOPER_MODE_SETTING) is None:
        set_setting(DATABASE_PATH, DEVELOPER_MODE_SETTING, "0")
    ensure_retraining_dataset_dirs(RETRAIN_DATASET_DIR, WASTE_CLASSES)

    app.config["MODEL_PATH"] = initialize_model_versions()
    classifier = WasteClassifier(app.config["MODEL_PATH"])
    rl_support = RLDecisionSupport(DATABASE_PATH)
    refresh_detection_review_flags(DATABASE_PATH, rl_support.confidence_threshold)

    app.extensions["smart_waste_state"] = AppState(
        classifier=classifier,
        rl_support=rl_support,
        camera=CameraService(),
        retraining_lock=threading.Lock(),
        active_retraining_job={},
        retraining_python=resolve_retraining_python(RETRAINING_DEVICE),
    )
    register_features(app)
    return app


app = create_app()


if __name__ == "__main__":
    debug_enabled = os.environ.get("FLASK_DEBUG", "").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    app.run(
        host=os.environ.get("FLASK_HOST", "127.0.0.1"),
        port=int(os.environ.get("FLASK_PORT", "5000")),
        debug=debug_enabled,
        request_handler=QuietProgressRequestHandler,
    )
