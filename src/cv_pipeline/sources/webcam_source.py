"""OpenCV webcam source separated from segmentation logic."""

from __future__ import annotations

import cv2
import numpy as np


class WebcamSource:
    """Context-managed RGB webcam frame source."""

    def __init__(self, camera_index: int = 0, *, width: int | None = None, height: int | None = None) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self._capture: cv2.VideoCapture | None = None

    def __enter__(self) -> "WebcamSource":
        self.open()
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()

    def open(self) -> None:
        """Open the camera device."""

        self._capture = cv2.VideoCapture(self.camera_index)
        if self.width is not None:
            self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        if self.height is not None:
            self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        if not self._capture.isOpened():
            raise RuntimeError(f"Could not open webcam index {self.camera_index}")

    def read(self) -> np.ndarray:
        """Read the next frame as RGB."""

        if self._capture is None:
            raise RuntimeError("WebcamSource is not open.")
        ok, frame_bgr = self._capture.read()
        if not ok or frame_bgr is None:
            raise RuntimeError("Could not read frame from webcam.")
        return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    def close(self) -> None:
        """Release the camera device."""

        if self._capture is not None:
            self._capture.release()
            self._capture = None
