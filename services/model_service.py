"""YOLO model wrapper used by the Flask routes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


class ModelLoadError(RuntimeError):
    """Raised when the classifier cannot load or run the trained model."""


@dataclass(frozen=True)
class Prediction:
    class_name: str
    confidence: float
    class_probabilities: dict[str, float]


class WasteClassifier:
    def __init__(self, model_path: Path) -> None:
        self.model_path = model_path
        self._model = None

    def set_model_path(self, model_path: Path) -> None:
        """Switch the active model for future predictions."""
        self.model_path = model_path
        self._model = None

    def _load(self):
        if self._model is not None:
            return self._model

        if not self.model_path.exists():
            raise ModelLoadError(f"Model file not found: {self.model_path}")

        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise ModelLoadError(
                "Ultralytics is not installed. Run: python -m pip install ultralytics"
            ) from error

        self._model = YOLO(str(self.model_path))
        return self._model

    def predict(self, image_path: Path) -> Prediction:
        model = self._load()
        result = model.predict(str(image_path), save=False, verbose=False)[0]

        if result.probs is not None:
            top_index = int(result.probs.top1)
            confidence = float(result.probs.top1conf)
            raw_probabilities = result.probs.data.tolist()
            class_probabilities = {
                str(result.names[index]): float(probability)
                for index, probability in enumerate(raw_probabilities)
            }
            return Prediction(
                class_name=str(result.names[top_index]),
                confidence=confidence,
                class_probabilities=class_probabilities,
            )

        if result.boxes is not None and len(result.boxes) > 0:
            best_box = max(result.boxes, key=lambda box: float(box.conf[0]))
            class_index = int(best_box.cls[0])
            confidence = float(best_box.conf[0])
            class_name = str(result.names[class_index])
            return Prediction(
                class_name=class_name,
                confidence=confidence,
                class_probabilities={class_name: confidence},
            )

        return Prediction(
            class_name="No waste detected",
            confidence=0.0,
            class_probabilities={},
        )
