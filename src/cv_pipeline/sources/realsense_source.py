"""Optional RealSense source skeleton.

This module deliberately keeps `pyrealsense2` optional. The rest of the
repository should not import RealSense-specific APIs.
"""

from __future__ import annotations

from cv_pipeline.data_models import RGBDFrame
from cv_pipeline.sources.rgbd_base import RGBDSource


class RealSenseSource(RGBDSource):
    """Placeholder for a future Intel RealSense RGB-D source."""

    def __init__(self) -> None:
        raise ImportError(
            "RealSenseSource is not implemented yet. Add pyrealsense2 support here "
            "when hardware is available; downstream code should not need changes."
        )

    def get_frame(self) -> RGBDFrame:
        raise NotImplementedError
