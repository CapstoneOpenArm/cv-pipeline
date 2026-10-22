"""RGB image loading helpers."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def load_rgb_image(path: str | Path) -> np.ndarray:
    """Load an image from disk as RGB uint8."""

    image_path = Path(path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError(f"OpenCV could not read image: {image_path}")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
