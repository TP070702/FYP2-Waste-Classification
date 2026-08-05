"""Model discovery, naming, activation, and rollback feature."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from flask import Blueprint, current_app, flash, redirect, url_for

from config import (
    BASE_DIR,
    DATABASE_PATH,
    FALLBACK_MODEL_PATH,
    LEGACY_MODEL_PATH,
    MODEL_DIR,
    TRAINED_MODEL_PATTERN,
)
from features.shared import get_state
from services.database import (
    activate_model_version,
    create_notification,
    get_active_model_version,
    get_model_version,
    get_model_versions,
    insert_model_version,
)


model_versions_bp = Blueprint("model_versions", __name__)


def model_version_number(path: Path) -> int:
    suffix = path.stem.removeprefix("waste_v").split("_", 1)[0]
    return int(suffix) if suffix.isdigit() else 0


def model_version_name(path: Path) -> str:
    version_number = model_version_number(path)
    if version_number:
        date_part = path.stem.rsplit("_", 1)[-1]
        if len(date_part) == 8 and date_part.isdigit():
            formatted_date = f"{date_part[:4]}-{date_part[4:6]}-{date_part[6:]}"
            return f"Waste v{version_number} - {formatted_date}"
        return f"Waste v{version_number}"
    if path.stem.startswith("waste_legacy"):
        date_part = path.stem.rsplit("_", 1)[-1]
        if len(date_part) == 8 and date_part.isdigit():
            formatted_date = f"{date_part[:4]}-{date_part[4:6]}-{date_part[6:]}"
            return f"Legacy - {formatted_date}"
        return "Legacy"
    return path.stem


def next_model_path() -> Path:
    version_numbers = [
        model_version_number(path) for path in MODEL_DIR.glob(TRAINED_MODEL_PATTERN)
    ]
    version_number = max(version_numbers, default=0) + 1
    return MODEL_DIR / f"waste_v{version_number}_{datetime.now():%Y%m%d}.pt"


def resolve_model_path() -> Path:
    trained_models = list(MODEL_DIR.glob(TRAINED_MODEL_PATTERN))
    if trained_models:
        return max(trained_models, key=model_version_number)
    if LEGACY_MODEL_PATH.exists():
        return LEGACY_MODEL_PATH
    return FALLBACK_MODEL_PATH


def relative_project_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(BASE_DIR).as_posix()
    except ValueError:
        return path.as_posix()


def resolve_active_model_path() -> Path:
    active_version = get_active_model_version(DATABASE_PATH)
    if active_version:
        candidate = (BASE_DIR / active_version["model_path"]).resolve()
        if candidate.exists():
            return candidate
    return resolve_model_path()


def initialize_model_versions() -> Path:
    """Register model files and return the active model path."""
    known_model_paths = {
        version["model_path"] for version in get_model_versions(DATABASE_PATH)
    }
    candidate_models = list(MODEL_DIR.glob("*.pt"))
    if FALLBACK_MODEL_PATH.exists():
        candidate_models.append(FALLBACK_MODEL_PATH)
    for model_path in sorted(
        set(candidate_models), key=lambda path: path.stat().st_mtime, reverse=True
    ):
        relative_path = relative_project_path(model_path)
        if relative_path not in known_model_paths:
            insert_model_version(
                DATABASE_PATH,
                model_path=relative_path,
                version_name=model_version_name(model_path),
                training_status="available",
                is_active=False,
            )
            known_model_paths.add(relative_path)

    active_version = get_active_model_version(DATABASE_PATH)
    if active_version is None:
        initial_model_path = resolve_model_path()
        initial_relative_path = relative_project_path(initial_model_path)
        versions = get_model_versions(DATABASE_PATH)
        matching_version = next(
            (
                version
                for version in versions
                if version["model_path"] == initial_relative_path
            ),
            None,
        )
        if matching_version:
            activate_model_version(DATABASE_PATH, int(matching_version["id"]))
        else:
            insert_model_version(
                DATABASE_PATH,
                model_path=initial_relative_path,
                version_name=model_version_name(initial_model_path),
                training_status="available",
                is_active=True,
            )

    return resolve_active_model_path()


@model_versions_bp.post("/model-versions/<int:model_version_id>/activate")
def activate_model(model_version_id: int):
    model_version = get_model_version(DATABASE_PATH, model_version_id)
    if model_version is None:
        flash("Model version was not found.")
        return redirect(url_for("settings"))

    model_path = (BASE_DIR / model_version["model_path"]).resolve()
    if not model_path.exists():
        flash("Model file is missing, so it cannot be activated.")
        return redirect(url_for("settings"))

    activate_model_version(DATABASE_PATH, model_version_id)
    current_app.config["MODEL_PATH"] = model_path
    get_state().classifier.set_model_path(model_path)
    create_notification(
        DATABASE_PATH,
        title="Model version activated",
        message=f"Active model changed to {model_version['version_name']}.",
        event_type="model_activated",
    )
    flash(f"Activated model version: {model_version['version_name']}.")
    return redirect(url_for("settings"))
