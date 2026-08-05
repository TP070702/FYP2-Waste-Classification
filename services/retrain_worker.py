"""Worker process for combined original-dataset and feedback retraining."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

from ultralytics import YOLO
import ultralytics.utils as ultralytics_utils

try:
    import torch
except ImportError:  # pragma: no cover - surfaced by the worker error path.
    torch = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Retrain YOLO classifier from the original dataset plus feedback images."
    )
    parser.add_argument("--active-model", required=True, type=Path)
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--expected-original-train", required=True, type=int)
    parser.add_argument("--expected-original-val", required=True, type=int)
    parser.add_argument("--expected-feedback", required=True, type=int)
    parser.add_argument("--output-model", required=True, type=Path)
    parser.add_argument("--progress-file", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=20)
    return parser.parse_args()


def write_progress(progress_file: Path, **payload: object) -> None:
    progress_file.parent.mkdir(parents=True, exist_ok=True)
    progress_file.write_text(
        json.dumps(
            {
                "updated_at": datetime.now().isoformat(timespec="seconds"),
                **payload,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def validate_dataset(
    dataset_dir: Path,
    *,
    expected_original_train: int,
    expected_original_val: int,
    expected_feedback: int,
) -> dict[str, int]:
    train_dir = dataset_dir / "train"
    val_dir = dataset_dir / "val"
    if not train_dir.exists() or not val_dir.exists():
        raise FileNotFoundError("Retraining dataset must contain train and val folders.")

    class_dirs = [path for path in train_dir.iterdir() if path.is_dir()]
    if not class_dirs:
        raise FileNotFoundError("Retraining dataset does not contain training classes.")

    counts = {
        "train": 0,
        "val": 0,
        "original_train": 0,
        "original_val": 0,
        "feedback_train": 0,
    }
    for class_dir in class_dirs:
        train_images = [path for path in class_dir.iterdir() if path.is_file()]
        val_images = [path for path in (val_dir / class_dir.name).iterdir() if path.is_file()]
        if not train_images:
            raise FileNotFoundError(f"No training images found for {class_dir.name}.")
        if not val_images:
            raise FileNotFoundError(f"No validation images found for {class_dir.name}.")
        counts["train"] += len(train_images)
        counts["val"] += len(val_images)
        counts["original_train"] += sum(path.name.startswith("original_") for path in train_images)
        counts["original_val"] += sum(path.name.startswith("original_") for path in val_images)
        counts["feedback_train"] += sum(path.name.startswith("feedback_") for path in train_images)

    expected_train = expected_original_train + expected_feedback
    expected_values = {
        "train": expected_train,
        "val": expected_original_val,
        "original_train": expected_original_train,
        "original_val": expected_original_val,
        "feedback_train": expected_feedback,
    }
    mismatches = [
        f"{name} expected {expected}, found {counts[name]}"
        for name, expected in expected_values.items()
        if counts[name] != expected
    ]
    if mismatches:
        raise RuntimeError(
            "Combined retraining dataset validation failed: " + "; ".join(mismatches)
        )
    return counts


def main() -> int:
    args = parse_args()
    active_model = args.active_model.resolve()
    dataset_dir = args.dataset_dir.resolve()
    output_model = args.output_model.resolve()
    run_dir = args.run_dir.resolve()

    try:
        if not active_model.exists():
            raise FileNotFoundError(f"Active model not found: {active_model}")
        if not re.fullmatch(r"waste_v[1-9]\d*_\d{8}\.pt", output_model.name):
            raise ValueError(
                "Invalid retrained model filename. Expected waste_vN_YYYYMMDD.pt, "
                f"received {output_model.name}. Restart Flask before retraining."
            )
        dataset_counts = validate_dataset(
            dataset_dir,
            expected_original_train=max(1, args.expected_original_train),
            expected_original_val=max(1, args.expected_original_val),
            expected_feedback=max(1, args.expected_feedback),
        )

        write_progress(
            args.progress_file,
            status="starting",
            stage="Preparing YOLO training",
            percent=5,
            message="Loading active model.",
        )

        model = YOLO(str(active_model))

        def on_fit_epoch_end(trainer) -> None:  # type: ignore[no-untyped-def]
            epoch = int(getattr(trainer, "epoch", 0)) + 1
            total_epochs = max(1, int(getattr(trainer, "epochs", args.epochs)))
            percent = min(92, 8 + int(84 * (epoch / total_epochs)))
            write_progress(
                args.progress_file,
                status="running",
                stage=f"Training epoch {epoch} of {total_epochs}",
                percent=percent,
                message="Fine-tuning YOLO with the original dataset and verified feedback images.",
            )

        model.add_callback("on_fit_epoch_end", on_fit_epoch_end)

        write_progress(
            args.progress_file,
            status="running",
            stage="Training started",
            percent=8,
            message="Fine-tuning YOLO with the original dataset and verified feedback images.",
        )
        print(
            "[Retraining] YOLO training started "
            f"(epochs={args.epochs}, imgsz={args.imgsz}, batch={args.batch}, "
            f"device={args.device}, workers={args.workers}, patience={args.patience})",
            flush=True,
        )
        print(
            "[Retraining] combined dataset "
            f"train={dataset_counts['train']} "
            f"({dataset_counts['original_train']} original + "
            f"{dataset_counts['feedback_train']} feedback), "
            f"val={dataset_counts['val']} original images",
            flush=True,
        )
        print(f"[Retraining] python={sys.executable}", flush=True)
        if torch is not None:
            print(
                "[Retraining] torch "
                f"{torch.__version__}, cuda={torch.version.cuda}, "
                f"available={torch.cuda.is_available()}, count={torch.cuda.device_count()}",
                flush=True,
            )
            if torch.cuda.is_available():
                print(f"[Retraining] gpu={torch.cuda.get_device_name(0)}", flush=True)
            elif args.device.lower() != "cpu":
                raise RuntimeError(
                    "The selected retraining Python runtime has a CPU-only PyTorch build. "
                    "Restart Flask so it can select the installed CUDA-enabled Python runtime."
                )

        # Keep Ultralytics' live carriage-return progress bar enabled. Flask's
        # polling access logs are suppressed in main.py so they cannot split it.
        ultralytics_utils.VERBOSE = True
        results = model.train(
            data=str(dataset_dir),
            epochs=max(1, args.epochs),
            imgsz=max(64, args.imgsz),
            batch=max(1, args.batch),
            device=args.device,
            workers=max(0, args.workers),
            patience=max(1, args.patience),
            project=str(run_dir),
            name="train",
            exist_ok=True,
            verbose=True,
        )

        best_model = Path(results.save_dir) / "weights" / "best.pt"
        if not best_model.exists():
            best_model = Path(results.save_dir) / "weights" / "last.pt"
        if not best_model.exists():
            raise FileNotFoundError("YOLO training finished but no output weight file was found.")

        write_progress(
            args.progress_file,
            status="saving",
            stage="Saving model version",
            percent=96,
            message="Copying the best retrained weights into the model folder.",
        )

        output_model.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_model, output_model)
        print(f"[Retraining] saved model to {output_model}", flush=True)

        write_progress(
            args.progress_file,
            status="completed",
            stage="Retraining completed",
            percent=100,
            message="New model version saved.",
            model_output_path=str(output_model),
            run_output_path=str(results.save_dir),
        )
        return 0
    except Exception as error:
        write_progress(
            args.progress_file,
            status="failed",
            stage="Retraining failed",
            percent=100,
            message=str(error),
        )
        print(str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
