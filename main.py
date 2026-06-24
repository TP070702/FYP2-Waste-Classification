"""Predict images with the YOLOv26n experiment model."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Iterable

import cv2
from ultralytics import YOLO


EXPERIMENT_DIR = Path(__file__).resolve().parent
MODEL_DIR = EXPERIMENT_DIR / "model"
MODEL_PREFIX = "waste_yolov26n"
LOCAL_INPUT_DIR = EXPERIMENT_DIR / "input"
OUTPUT_DIR = EXPERIMENT_DIR / "output"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict with YOLOv26n experiment model")
    parser.add_argument(
        "--source",
        default=None,
        help="Image file or folder inside this folder",
    )
    return parser.parse_args()


def resolve_source(source_arg: str | None) -> Path:
    if source_arg:
        return Path(source_arg).expanduser().resolve()

    return LOCAL_INPUT_DIR.resolve()


def resolve_model_path() -> Path:
    timestamped_models = sorted(MODEL_DIR.glob(f"{MODEL_PREFIX}_*.pt"))
    if timestamped_models:
        return timestamped_models[-1]

    legacy_model = MODEL_DIR / f"{MODEL_PREFIX}.pt"
    if legacy_model.exists():
        return legacy_model

    raise FileNotFoundError(
        f"Experiment model not found in {MODEL_DIR}. Train it first."
    )


def iter_images(source: Path) -> Iterable[Path]:
    if source.is_file() and source.suffix.lower() in IMAGE_EXTENSIONS:
        yield source
        return

    if source.is_dir():
        for path in sorted(source.iterdir()):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                yield path


def predict() -> list[dict[str, str | float]]:
    args = parse_args()
    source = resolve_source(args.source)
    output_dir = OUTPUT_DIR.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = resolve_model_path()

    images = list(iter_images(source))
    if not images:
        raise FileNotFoundError(f"No images found in {source}")

    model = YOLO(str(model_path))
    rows: list[dict[str, str | float]] = []

    for image_path in images:
        result = model.predict(str(image_path), save=False, verbose=False)[0]
        top_index = int(result.probs.top1)
        confidence = float(result.probs.top1conf)
        class_name = result.names[top_index]

        annotated = result.plot()
        output_image = output_dir / f"{image_path.stem}_yolov26n.jpg"
        cv2.imwrite(str(output_image), annotated)

        rows.append(
            {
                "image": image_path.name,
                "prediction": class_name,
                "confidence": round(confidence, 4),
                "output_file": output_image.name,
            }
        )

    csv_path = output_dir / "predictions_yolov26n.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["image", "prediction", "confidence", "output_file"],
        )
        writer.writeheader()
        writer.writerows(rows)

    return rows


if __name__ == "__main__":
    predictions = predict()
    for item in predictions:
        print(
            f"{item['image']}: {item['prediction']} "
            f"({float(item['confidence']) * 100:.2f}%)"
        )
