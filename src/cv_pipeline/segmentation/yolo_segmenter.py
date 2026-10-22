"""Ultralytics YOLO segmentation adapter.

This adapter is intentionally the only module that knows about Ultralytics
result objects. Generic pretrained YOLO segmentation models are useful for
validating the software path, but they should not be assumed to segment hands
or arbitrary trays correctly. A custom trained segmentation model will likely
be needed for the final handover task.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Mapping

import cv2
import numpy as np

from cv_pipeline.data_models import SegmentationInstance, SegmentationResult
from cv_pipeline.segmentation.base import Segmenter


class YoloSegmenter(Segmenter):
    """CPU-friendly Ultralytics YOLO segmentation adapter."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        device: str = "cpu",
        confidence_threshold: float = 0.25,
        image_size: int = 640,
        class_aliases: Mapping[str, str] | None = None,
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "Ultralytics is required for YoloSegmenter. Install requirements.txt "
                "or use another Segmenter implementation."
            ) from exc

        self.model_path = str(model_path)
        self.device = device
        self.confidence_threshold = confidence_threshold
        self.image_size = image_size
        self.class_aliases = dict(class_aliases or {})
        self._model = YOLO(self.model_path)

    def segment(self, image: np.ndarray) -> SegmentationResult:
        """Segment one RGB image and return repository-native mask objects."""

        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Expected RGB image with shape HxWx3, got {image.shape}")

        results = self._model.predict(
            source=image,
            device=self.device,
            conf=self.confidence_threshold,
            imgsz=self.image_size,
            verbose=False,
        )
        result = results[0]
        image_shape = image.shape[:2]

        if result.masks is None or result.boxes is None:
            return SegmentationResult(instances=tuple(), image_shape=image_shape)

        masks = result.masks.data.cpu().numpy()
        class_ids = result.boxes.cls.cpu().numpy().astype(int)
        confidences = result.boxes.conf.cpu().numpy().astype(float)
        names = result.names

        class_counts: defaultdict[str, int] = defaultdict(int)
        instances: list[SegmentationInstance] = []
        for mask, class_id, confidence in zip(masks, class_ids, confidences):
            raw_name = str(names.get(int(class_id), class_id))
            class_name = self.class_aliases.get(raw_name, raw_name)
            index = class_counts[class_name]
            class_counts[class_name] += 1
            instance_id = f"{class_name}_{index}"

            resized_mask = cv2.resize(
                mask.astype(np.float32),
                (image_shape[1], image_shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
            binary_mask = resized_mask >= 0.5

            instances.append(
                SegmentationInstance(
                    class_name=class_name,
                    mask=binary_mask,
                    confidence=float(confidence),
                    instance_id=instance_id,
                )
            )

        return SegmentationResult(instances=tuple(instances), image_shape=image_shape)
