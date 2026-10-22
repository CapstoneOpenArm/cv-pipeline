"""Point-cloud encoder interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class PointCloudEncoder(ABC):
    """Interface for encoders that convert Nx3 points into feature vectors."""

    @abstractmethod
    def encode(self, points: np.ndarray) -> np.ndarray:
        """Encode a single point cloud with shape Nx3."""
