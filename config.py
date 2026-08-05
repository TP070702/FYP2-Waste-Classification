"""Application paths and existing runtime settings."""

from __future__ import annotations

import os
from pathlib import Path
from uuid import uuid4

from flask import Flask


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "model"
TRAINED_MODEL_PATTERN = "waste_v*.pt"
LEGACY_MODEL_PATH = MODEL_DIR / "waste_legacy_20260624.pt"
FALLBACK_MODEL_PATH = LEGACY_MODEL_PATH
UPLOAD_DIR = BASE_DIR / "images" / "upload"
CAMERA_DIR = BASE_DIR / "images" / "camera"
FEEDBACK_DIR = BASE_DIR / "images" / "feedback"
RETRAIN_DATASET_DIR = BASE_DIR / "retrain_dataset"
DATABASE_PATH = BASE_DIR / "instance" / "smart_waste.sqlite3"
ULTRALYTICS_CONFIG_DIR = BASE_DIR / "instance" / "ultralytics"

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
WASTE_CLASSES = ["general", "glass", "metal", "paper_cardboard", "plastic"]
DEFAULT_RETRAINING_THRESHOLD = 10
DEVELOPER_MODE_SETTING = "developer_mode"

RETRAINING_EPOCHS = 100
RETRAINING_IMAGE_SIZE = 320
RETRAINING_BATCH_SIZE = 16
RETRAINING_PATIENCE = 20
RETRAINING_WORKERS = 4
RETRAINING_DEVICE = os.environ.get("RETRAINING_DEVICE", "cuda")


def configure_app(app: Flask) -> None:
    """Apply the same Flask configuration used before the refactor."""
    app.config.update(
        SECRET_KEY=os.environ.get("FLASK_SECRET_KEY") or uuid4().hex,
        DATABASE_PATH=DATABASE_PATH,
        UPLOAD_DIR=UPLOAD_DIR,
        CAMERA_DIR=CAMERA_DIR,
        FEEDBACK_DIR=FEEDBACK_DIR,
        RETRAIN_DATASET_DIR=RETRAIN_DATASET_DIR,
        MAX_CONTENT_LENGTH=8 * 1024 * 1024,
    )


def ensure_application_directories() -> None:
    """Create local folders required by the web application."""
    for folder in (
        UPLOAD_DIR,
        CAMERA_DIR,
        FEEDBACK_DIR,
        RETRAIN_DATASET_DIR,
        DATABASE_PATH.parent,
        ULTRALYTICS_CONFIG_DIR,
    ):
        folder.mkdir(parents=True, exist_ok=True)
