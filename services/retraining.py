"""Retraining readiness and dataset preparation helpers."""

from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from werkzeug.utils import secure_filename

from services.database import get_unused_retraining_counts


IMAGE_SUFFIXES = {
    ".avif",
    ".bmp",
    ".dng",
    ".heic",
    ".heif",
    ".jp2",
    ".jpeg",
    ".jpeg2000",
    ".jpg",
    ".mpo",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
}


def label_for_display(class_name: str) -> str:
    if class_name == "paper_cardboard":
        return "Paper & Cardboard"
    return class_name.replace("_", " ").title()


def ensure_retraining_dataset_dirs(retrain_dataset_dir: Path, class_names: list[str]) -> None:
    for class_name in class_names:
        (retrain_dataset_dir / class_name).mkdir(parents=True, exist_ok=True)


def check_retraining_ready(
    database_path: Path,
    class_names: list[str],
    thresholds: dict[str, int],
) -> dict:
    counts = get_unused_retraining_counts(database_path, class_names)
    missing = {
        class_name: max(int(thresholds[class_name]) - counts[class_name], 0)
        for class_name in class_names
    }
    ready = all(value == 0 for value in missing.values())
    return {
        "ready": ready,
        "counts": counts,
        "missing": missing,
        "thresholds": thresholds,
    }


def copy_detection_for_retraining(
    *,
    base_dir: Path,
    retrain_dataset_dir: Path,
    detection: dict,
    correct_label: str,
) -> str | None:
    source_path = (base_dir / detection["image_path"]).resolve()
    images_root = (base_dir / "images").resolve()
    if not source_path.exists():
        return None
    if images_root not in source_path.parents:
        return None

    class_dir = retrain_dataset_dir / correct_label
    class_dir.mkdir(parents=True, exist_ok=True)

    safe_stem = secure_filename(source_path.stem) or "waste"
    suffix = source_path.suffix.lower() or ".jpg"
    image_name = (
        f"{datetime.now():%Y%m%d_%H%M%S}_"
        f"detection_{detection['id']}_{uuid4().hex[:8]}_{safe_stem}{suffix}"
    )
    destination = class_dir / image_name
    shutil.copy2(source_path, destination)
    return destination.relative_to(base_dir).as_posix()


def prepare_retraining_dataset(
    *,
    base_dir: Path,
    original_dataset_dir: Path,
    job_dir: Path,
    feedback_items: list[dict],
    class_names: list[str],
) -> dict:
    """Build a YOLO dataset containing the originals plus verified feedback."""
    dataset_dir = job_dir / "dataset"
    original_dataset_dir = original_dataset_dir.resolve()
    retraining_images_root = (base_dir / "retrain_dataset").resolve()
    used_feedback_ids: list[int] = []
    class_counts = {class_name: 0 for class_name in class_names}
    original_counts = {
        split: {class_name: 0 for class_name in class_names}
        for split in ("train", "val")
    }

    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)

    for split in ("train", "val"):
        for class_name in class_names:
            (dataset_dir / split / class_name).mkdir(parents=True, exist_ok=True)

    def link_or_copy(source: Path, destination: Path) -> None:
        try:
            destination.hardlink_to(source)
        except OSError:
            shutil.copy2(source, destination)

    for split in ("train", "val"):
        for class_name in class_names:
            source_class_dir = original_dataset_dir / split / class_name
            if not source_class_dir.is_dir():
                raise FileNotFoundError(f"Original dataset class folder not found: {source_class_dir}")

            original_images = sorted(
                path
                for path in source_class_dir.iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            )
            if not original_images:
                raise FileNotFoundError(f"No original images found in: {source_class_dir}")

            destination_class_dir = dataset_dir / split / class_name
            for index, source_path in enumerate(original_images, start=1):
                destination_name = f"original_{index:06d}_{source_path.name}"
                link_or_copy(source_path, destination_class_dir / destination_name)
            original_counts[split][class_name] = len(original_images)

    for item in feedback_items:
        correct_label = str(item.get("correct_label") or "")
        image_path = item.get("retrain_image_path")
        if correct_label not in class_counts or not image_path:
            continue

        source_path = (base_dir / str(image_path)).resolve()
        if not source_path.exists():
            continue
        if retraining_images_root not in source_path.parents:
            continue
        if source_path.suffix.lower() not in IMAGE_SUFFIXES:
            continue

        suffix = source_path.suffix.lower()
        destination_name = (
            f"feedback_{item['id']}_detection_{item['detection_id']}_"
            f"{uuid4().hex[:8]}{suffix}"
        )
        link_or_copy(source_path, dataset_dir / "train" / correct_label / destination_name)
        used_feedback_ids.append(int(item["id"]))
        class_counts[correct_label] += 1

    feedback_image_count = sum(class_counts.values())
    original_train_count = sum(original_counts["train"].values())
    original_val_count = sum(original_counts["val"].values())

    return {
        "dataset_dir": dataset_dir,
        "used_feedback_ids": sorted(set(used_feedback_ids)),
        "class_counts": class_counts,
        "image_count": feedback_image_count,
        "original_counts": original_counts,
        "original_train_count": original_train_count,
        "original_val_count": original_val_count,
        "combined_train_count": original_train_count + feedback_image_count,
    }
