"""Train a YOLOv26n classification experiment without touching the main model."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from datetime import datetime
from pathlib import Path

from ultralytics import YOLO


EXPERIMENT_DIR = Path(__file__).resolve().parent
RUNS_DIR = EXPERIMENT_DIR / "runs"
MODEL_DIR = EXPERIMENT_DIR / "model"
LOCAL_DATASET_DIR = EXPERIMENT_DIR / "dataset"
BASE_MODEL_DIR = MODEL_DIR / "base"
LOCAL_BASE_MODEL = BASE_MODEL_DIR / "yolo26n-cls.pt"
EXPECTED_CLASSES = {"general", "glass", "metal", "paper_cardboard", "plastic"}


def model_version_number(path: Path) -> int:
    suffix = path.stem.removeprefix("waste_v").split("_", 1)[0]
    return int(suffix) if suffix.isdigit() else 0


def next_model_path() -> Path:
    version_numbers = [model_version_number(path) for path in MODEL_DIR.glob("waste_v*.pt")]
    version_number = max(version_numbers, default=0) + 1
    return MODEL_DIR / f"waste_v{version_number}_{datetime.now():%Y%m%d}.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLOv26n waste classifier")
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Dataset folder inside this folder",
    )
    parser.add_argument(
        "--base-model",
        type=Path,
        default=None,
        help="Base weights inside this folder",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--patience",
        type=int,
        default=20,
        help="Stop early after this many epochs without improvement",
    )
    return parser.parse_args()


def validate_dataset_dir(dataset_dir: Path) -> None:
    for split in ("train", "val"):
        split_dir = dataset_dir / split
        if not split_dir.exists():
            raise FileNotFoundError(f"Missing dataset split: {split_dir}")

        found_classes = {path.name for path in split_dir.iterdir() if path.is_dir()}
        missing = EXPECTED_CLASSES - found_classes
        extra = found_classes - EXPECTED_CLASSES

        if missing:
            raise ValueError(f"{split_dir} is missing classes: {sorted(missing)}")
        if extra:
            raise ValueError(f"{split_dir} has unexpected classes: {sorted(extra)}")


def resolve_dataset_dir(data_arg: Path | None) -> Path:
    if data_arg is not None:
        return data_arg.expanduser().resolve()

    if LOCAL_DATASET_DIR.exists():
        return LOCAL_DATASET_DIR.resolve()

    raise FileNotFoundError(
        f"Dataset not found: {LOCAL_DATASET_DIR}. Put the dataset there or pass --data."
    )


def resolve_base_model(base_model_arg: Path | None) -> Path:
    if base_model_arg is not None:
        return base_model_arg.expanduser().resolve()

    if LOCAL_BASE_MODEL.exists():
        return LOCAL_BASE_MODEL.resolve()

    raise FileNotFoundError(
        f"Base weights not found: {LOCAL_BASE_MODEL}. Put the weights there or pass --base-model."
    )


def get_last_epoch(run_dir: Path) -> int | None:
    results_file = run_dir / "results.csv"
    if not results_file.exists():
        return None

    with results_file.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        last_row = None
        for row in reader:
            last_row = row

    if not last_row or "epoch" not in last_row:
        return None

    try:
        return int(float(last_row["epoch"]))
    except (TypeError, ValueError):
        return None


def train() -> Path:
    args = parse_args()
    dataset_dir = resolve_dataset_dir(args.data)
    base_model = resolve_base_model(args.base_model)
    if not dataset_dir.exists():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_dir}. Put the dataset in {LOCAL_DATASET_DIR} or pass --data."
        )

    if not base_model.exists():
        raise FileNotFoundError(
            f"Base weights not found: {base_model}. Put them in {LOCAL_BASE_MODEL} or pass --base-model."
        )

    validate_dataset_dir(dataset_dir)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(base_model))
    results = model.train(
        data=str(dataset_dir),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        patience=args.patience,
        project=str(RUNS_DIR),
        name="train",
        exist_ok=True,
    )

    best_model = Path(results.save_dir) / "weights" / "best.pt"
    if not best_model.exists():
        raise FileNotFoundError(f"Training finished, but best.pt was not found: {best_model}")

    trained_model = next_model_path()
    shutil.copy2(best_model, trained_model)

    last_epoch = get_last_epoch(Path(results.save_dir))
    if last_epoch is not None:
        print(f"Training stopped after epoch {last_epoch}.")
    else:
        print(f"Training finished; run log not found at {Path(results.save_dir) / 'results.csv'}.")

    summary = {
        "base_model": args.base_model,
        "resolved_base_model": str(base_model),
        "dataset": str(dataset_dir),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "patience": args.patience,
        "best_model": str(trained_model),
        "run_dir": str(results.save_dir),
    }
    (RUNS_DIR / "training_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    return trained_model


if __name__ == "__main__":
    trained_model = train()
    print(f"YOLOv26n experiment model saved to: {trained_model}")
