"""OpenCV camera utilities for live smart-bin simulation."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np


@dataclass(frozen=True)
class CameraCapture:
    image_path: Path
    motion_score: float


class CameraService:
    def __init__(
        self,
        *,
        camera_index: int = 0,
        motion_threshold: float = 8.0,
        capture_cooldown: float = 5.0,
    ) -> None:
        self.camera_index = camera_index
        self.motion_threshold = motion_threshold
        self.capture_cooldown = capture_cooldown
        self._capture: cv2.VideoCapture | None = None
        self._lock = threading.Lock()
        self._last_frame: np.ndarray | None = None
        self._previous_roi_gray: np.ndarray | None = None
        self._last_motion_score = 0.0
        self._last_auto_capture_at = 0.0

    def start(self) -> bool:
        with self._lock:
            if self._capture is not None and self._capture.isOpened():
                return True

            capture = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
            if not capture.isOpened():
                capture.release()
                return False

            capture.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
            self._capture = capture
            return True

    def read_frame(self) -> np.ndarray | None:
        if not self.start():
            return None

        with self._lock:
            if self._capture is None:
                return None

            ok, frame = self._capture.read()
            if not ok:
                return None

            self._last_frame = frame.copy()
            self._last_motion_score = self._calculate_motion(frame)
            return frame

    def generate_frames(self):
        while True:
            frame = self.read_frame()
            if frame is None:
                frame = self._placeholder_frame()
                time.sleep(0.5)
            else:
                frame = self._draw_overlay(frame)

            ok, buffer = cv2.imencode(".jpg", frame)
            if not ok:
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
            )

    def capture_image(self, output_dir: Path, *, prefix: str = "camera") -> CameraCapture | None:
        frame = self.read_frame()
        if frame is None:
            return None

        output_dir.mkdir(parents=True, exist_ok=True)
        image_path = output_dir / f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:8]}.jpg"
        cv2.imwrite(str(image_path), frame)
        return CameraCapture(image_path=image_path, motion_score=self._last_motion_score)

    def capture_on_motion(self, output_dir: Path) -> CameraCapture | None:
        frame = self.read_frame()
        if frame is None:
            return None

        now = time.time()
        if self._last_motion_score < self.motion_threshold:
            return None
        if now - self._last_auto_capture_at < self.capture_cooldown:
            return None

        self._last_auto_capture_at = now
        output_dir.mkdir(parents=True, exist_ok=True)
        image_path = output_dir / f"camera_auto_{time.strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:8]}.jpg"
        cv2.imwrite(str(image_path), frame)
        return CameraCapture(image_path=image_path, motion_score=self._last_motion_score)

    def status(self) -> dict[str, float | bool]:
        return {
            "available": self.start(),
            "motion_score": round(self._last_motion_score, 2),
            "motion_threshold": self.motion_threshold,
        }

    def _roi_bounds(self, frame: np.ndarray) -> tuple[int, int, int, int]:
        height, width = frame.shape[:2]
        roi_width = int(width * 0.56)
        roi_height = int(height * 0.52)
        x1 = (width - roi_width) // 2
        y1 = (height - roi_height) // 2
        return x1, y1, x1 + roi_width, y1 + roi_height

    def _calculate_motion(self, frame: np.ndarray) -> float:
        x1, y1, x2, y2 = self._roi_bounds(frame)
        roi = frame[y1:y2, x1:x2]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)

        if self._previous_roi_gray is None:
            self._previous_roi_gray = gray
            return 0.0

        diff = cv2.absdiff(self._previous_roi_gray, gray)
        self._previous_roi_gray = gray
        return float(np.mean(diff))

    def _draw_overlay(self, frame: np.ndarray) -> np.ndarray:
        x1, y1, x2, y2 = self._roi_bounds(frame)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (24, 181, 130), 3)
        cv2.putText(
            frame,
            f"Detection area | motion {self._last_motion_score:.2f}",
            (x1, max(32, y1 - 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (24, 181, 130),
            2,
            cv2.LINE_AA,
        )
        return frame

    def _placeholder_frame(self) -> np.ndarray:
        frame = np.full((540, 960, 3), (35, 44, 47), dtype=np.uint8)
        cv2.putText(
            frame,
            "Camera not available",
            (310, 250),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (230, 238, 234),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            "Connect a webcam or check camera permissions",
            (235, 300),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (170, 184, 178),
            2,
            cv2.LINE_AA,
        )
        return frame
