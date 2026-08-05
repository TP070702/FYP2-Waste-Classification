"""Manual image upload and classification feature."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from uuid import uuid4

from flask import Blueprint, current_app, flash, redirect, render_template, request, url_for
from werkzeug.utils import secure_filename

from config import ALLOWED_EXTENSIONS, UPLOAD_DIR, WASTE_CLASSES
from features.classification import classify_and_store
from services.model_service import ModelLoadError


upload_bp = Blueprint("upload", __name__)


@upload_bp.get("/upload")
def upload_mode():
    return render_template(
        "index.html",
        model_path=current_app.config["MODEL_PATH"],
        result=None,
        waste_classes=WASTE_CLASSES,
    )


@upload_bp.post("/upload")
def upload_image():
    uploaded_file = request.files.get("image")
    if not uploaded_file or uploaded_file.filename == "":
        flash("Please choose an image before running detection.")
        return redirect(url_for("upload_mode"))

    original_name = secure_filename(uploaded_file.filename)
    extension = Path(original_name).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        flash("Supported image formats: JPG, PNG, BMP, and WEBP.")
        return redirect(url_for("upload_mode"))

    image_name = f"{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}{extension}"
    image_path = UPLOAD_DIR / image_name
    uploaded_file.save(image_path)

    try:
        result = classify_and_store(image_path, "upload")
    except ModelLoadError as error:
        flash(str(error))
        return redirect(url_for("upload_mode"))

    return render_template(
        "index.html",
        model_path=current_app.config["MODEL_PATH"],
        result=result,
        waste_classes=WASTE_CLASSES,
    )
