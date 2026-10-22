"""RGB-D source interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

from cv_pipeline.data_models import RGBDFrame


class RGBDSource(ABC):
    """Interface for any source that can produce aligned RGB-D frames."""

    @abstractmethod
    def get_frame(self) -> RGBDFrame:
        """Return the next RGB-D frame with depth in meters."""
