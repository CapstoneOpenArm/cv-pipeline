"""Segmenter for the deterministic synthetic RGB-D scene."""

from __future__ import annotations

import numpy as np

from cv_pipeline.data_models import SegmentationInstance, SegmentationResult
from cv_pipeline.segmentation.base import Segmenter


class SyntheticColorSegmenter(Segmenter):
    """Recover masks from the colors used by SyntheticRGBDSource."""

    def segment(self, image: np.ndarray) -> SegmentationResult:
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Expected RGB image with shape HxWx3, got {image.shape}")

        tray_mask = np.all(image == np.array([180, 150, 70], dtype=np.uint8), axis=2)
        hand_mask = np.all(image == np.array([210, 165, 130], dtype=np.uint8), axis=2)
        hand_components = _connected_components(hand_mask)

        instances: list[SegmentationInstance] = []
        for index, mask in enumerate(hand_components[:2]):
            instances.append(SegmentationInstance("hand", mask, 1.0, f"hand_{index}"))
        if np.any(tray_mask):
            instances.append(SegmentationInstance("tray", tray_mask, 1.0, "tray_0"))
        return SegmentationResult(instances=tuple(instances), image_shape=image.shape[:2])


def _connected_components(mask: np.ndarray) -> list[np.ndarray]:
    import cv2

    count, labels = cv2.connectedComponents(mask.astype(np.uint8))
    components: list[np.ndarray] = []
    for label in range(1, count):
        component = labels == label
        if np.any(component):
            components.append(component)
    components.sort(key=lambda item: int(np.nonzero(item)[1].min()))
    return components
