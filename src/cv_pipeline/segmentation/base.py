"""Segmentation interface used by the rest of the pipeline."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from cv_pipeline.data_models import SegmentationResult


class Segmenter(ABC):
    """Interface for models that produce object-instance masks from RGB images."""

    @abstractmethod
    def segment(self, image: np.ndarray) -> SegmentationResult:
        """Segment an RGB image of shape HxWx3."""
