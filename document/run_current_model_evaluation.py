"""Generate fresh validation metrics and presentation charts for the active model."""

from __future__ import annotations

import csv
import json
import shutil
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
from ultralytics import YOLO

matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "model" / "waste_v2_20260624.pt"
DATASET_DIR = BASE_DIR / "dataset"
OUTPUT_DIR = Path(__file__).resolve().parent / "model_evaluation_20260907"


def metric_value(metrics: object, key: str, fallback: str) -> float:
    results = getattr(metrics, "results_dict", {})
    return float(results.get(key, getattr(metrics, fallback)))


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(MODEL_PATH))
    metrics = model.val(
        data=str(DATASET_DIR),
        split="val",
        imgsz=320,
        batch=16,
        device="cpu",
        workers=0,
        plots=True,
        project=str(OUTPUT_DIR),
        name="ultralytics_validation",
        exist_ok=True,
        verbose=False,
    )

    class_names = [str(model.names[index]) for index in sorted(model.names)]
    class_count = len(class_names)
    matrix = np.asarray(metrics.confusion_matrix.matrix, dtype=float)[:class_count, :class_count]
    true_totals = matrix.sum(axis=0)
    predicted_totals = matrix.sum(axis=1)
    true_positives = np.diag(matrix)
    precision = np.divide(true_positives, predicted_totals, out=np.zeros(class_count), where=predicted_totals != 0)
    recall = np.divide(true_positives, true_totals, out=np.zeros(class_count), where=true_totals != 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(class_count), where=(precision + recall) != 0)
    support = true_totals.astype(int)

    top1 = metric_value(metrics, "metrics/accuracy_top1", "top1")
    top5 = metric_value(metrics, "metrics/accuracy_top5", "top5")
    total_images = int(support.sum())
    overall_accuracy = float(true_positives.sum() / total_images)

    rows = []
    for index, class_name in enumerate(class_names):
        rows.append(
            {
                "class_name": class_name,
                "precision": round(float(precision[index]), 4),
                "recall": round(float(recall[index]), 4),
                "f1_score": round(float(f1[index]), 4),
                "support": int(support[index]),
            }
        )

    with (OUTPUT_DIR / "per_class_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "evaluation_timestamp": datetime.now().isoformat(timespec="seconds"),
        "model": str(MODEL_PATH.relative_to(BASE_DIR)),
        "evaluation_split": "validation",
        "device": "cpu",
        "image_size": 320,
        "validation_images": total_images,
        "classes": class_names,
        "top1_accuracy": round(top1, 4),
        "top1_accuracy_percent": round(top1 * 100, 2),
        "top5_accuracy": round(top5, 4),
        "top5_accuracy_percent": round(top5 * 100, 2),
        "accuracy_from_confusion_matrix": round(overall_accuracy, 4),
        "macro_precision": round(float(np.mean(precision)), 4),
        "macro_recall": round(float(np.mean(recall)), 4),
        "macro_f1_score": round(float(np.mean(f1)), 4),
        "weighted_f1_score": round(float(np.average(f1, weights=support)), 4),
    }
    (OUTPUT_DIR / "evaluation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    summary_text = [
        "SMART WASTE CLASSIFICATION - FRESH VALIDATION EVALUATION",
        f"Model: {summary['model']}",
        f"Evaluation date: {summary['evaluation_timestamp']}",
        "Split: validation (not a separate test set)",
        f"Validation images: {total_images}",
        f"Top-1 accuracy: {summary['top1_accuracy_percent']:.2f}%",
        f"Macro precision: {summary['macro_precision'] * 100:.2f}%",
        f"Macro recall: {summary['macro_recall'] * 100:.2f}%",
        f"Macro F1-score: {summary['macro_f1_score'] * 100:.2f}%",
        f"Weighted F1-score: {summary['weighted_f1_score'] * 100:.2f}%",
        "Top-5 accuracy is included in JSON only; it is not presentation-useful because there are five classes.",
    ]
    (OUTPUT_DIR / "evaluation_summary.txt").write_text("\n".join(summary_text) + "\n", encoding="utf-8")

    positions = np.arange(class_count)
    height = 0.22
    labels = [name.replace("_", " ").title() for name in class_names]
    figure, axis = plt.subplots(figsize=(12, 7.2))
    metric_bars = [
        (axis.barh(positions - height, precision * 100, height, label="Precision", color="#176b87"), precision),
        (axis.barh(positions, recall * 100, height, label="Recall", color="#3a9d75"), recall),
        (axis.barh(positions + height, f1 * 100, height, label="F1-score", color="#e39a2e"), f1),
    ]
    axis.set_title("Per-Class Validation Performance", fontsize=18, fontweight="bold", pad=16)
    axis.set_xlabel("Score (%)", fontweight="bold")
    axis.set_xlim(0, 108)
    axis.set_yticks(positions, labels)
    axis.invert_yaxis()
    axis.grid(axis="x", alpha=0.22)
    axis.legend(ncols=3, loc="lower center", bbox_to_anchor=(0.5, -0.19), frameon=False, fontsize=11)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "per_class_precision_recall_f1.png", dpi=220, bbox_inches="tight")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(10, 5.6))
    axis.axis("off")
    axis.text(0.5, 0.87, "YOLO26n Waste Classification Model", ha="center", va="center", fontsize=20, fontweight="bold", color="#124e3c")
    cards = [
        ("Validation Top-1 Accuracy", f"{summary['top1_accuracy_percent']:.2f}%"),
        ("Macro F1-Score", f"{summary['macro_f1_score'] * 100:.2f}%"),
        ("Validation Images", str(total_images)),
        ("Classes", str(class_count)),
    ]
    for index, (label, value) in enumerate(cards):
        left = 0.06 + (index % 2) * 0.47
        bottom = 0.45 - (index // 2) * 0.30
        axis.text(
            left + 0.20,
            bottom + 0.11,
            f"{value}\n{label}",
            ha="center",
            va="center",
            fontsize=17,
            fontweight="bold",
            color="#12332b",
            bbox={"boxstyle": "round,pad=0.8", "facecolor": "#e9f3ed", "edgecolor": "#2a6a54", "linewidth": 1.5},
        )
    axis.text(0.5, 0.06, "Evaluation performed on the repository validation split; not a separate test set.", ha="center", fontsize=10, color="#444444")
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "evaluation_overview.png", dpi=220, bbox_inches="tight")
    plt.close(figure)

    validation_dir = OUTPUT_DIR / "ultralytics_validation"
    for filename in ("confusion_matrix.png", "confusion_matrix_normalized.png"):
        source = validation_dir / filename
        if source.exists():
            shutil.copy2(source, OUTPUT_DIR / f"current_model_{filename}")
    training_results = BASE_DIR / "runs" / "train" / "results.png"
    if training_results.exists():
        shutil.copy2(training_results, OUTPUT_DIR / "training_learning_curves.png")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
