"""Shared typed data structures passed between pipeline modules."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import numpy as np


def _as_bool_mask(mask: np.ndarray) -> np.ndarray:
    if mask.ndim != 2:
        raise ValueError(f"Mask must have shape HxW, got {mask.shape}")
    return mask.astype(bool, copy=False)


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole camera intrinsics for metric back-projection."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    def __post_init__(self) -> None:
        if self.fx <= 0 or self.fy <= 0:
            raise ValueError("Camera focal lengths fx and fy must be positive.")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Camera width and height must be positive.")
        values = np.array([self.fx, self.fy, self.cx, self.cy], dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError("Camera intrinsics must be finite numbers.")

    @property
    def image_shape(self) -> tuple[int, int]:
        """Return image shape as (height, width)."""

        return (self.height, self.width)


@dataclass(frozen=True)
class RGBDFrame:
    """RGB image, metric depth map, and intrinsics for one aligned frame."""

    rgb: np.ndarray
    depth: np.ndarray
    intrinsics: CameraIntrinsics
    timestamp: float | None = None

    def __post_init__(self) -> None:
        if self.rgb.ndim != 3 or self.rgb.shape[2] != 3:
            raise ValueError(f"RGB image must have shape HxWx3, got {self.rgb.shape}")
        if self.depth.ndim != 2:
            raise ValueError(f"Depth must have shape HxW, got {self.depth.shape}")
        if self.rgb.shape[:2] != self.depth.shape:
            raise ValueError(
                f"RGB/depth shapes must match, got {self.rgb.shape[:2]} and {self.depth.shape}"
            )
        if self.depth.shape != self.intrinsics.image_shape:
            raise ValueError(
                "Depth shape must match intrinsics height/width, "
                f"got {self.depth.shape} and {self.intrinsics.image_shape}"
            )


@dataclass(frozen=True)
class SegmentationInstance:
    """One segmented object instance with a binary image mask."""

    class_name: str
    mask: np.ndarray
    confidence: float
    instance_id: str
    side: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "mask", _as_bool_mask(self.mask))
        if not self.class_name:
            raise ValueError("SegmentationInstance.class_name must be non-empty.")
        if not self.instance_id:
            raise ValueError("SegmentationInstance.instance_id must be non-empty.")
        if not np.isfinite(self.confidence):
            raise ValueError("Segmentation confidence must be finite.")


@dataclass(frozen=True)
class SegmentationResult:
    """Collection of segmentation instances for a single RGB frame."""

    instances: tuple[SegmentationInstance, ...]
    image_shape: tuple[int, int]

    def __post_init__(self) -> None:
        if len(self.image_shape) != 2:
            raise ValueError("image_shape must be (height, width).")
        for instance in self.instances:
            if instance.mask.shape != self.image_shape:
                raise ValueError(
                    f"Mask for {instance.instance_id} has shape {instance.mask.shape}, "
                    f"expected {self.image_shape}"
                )


@dataclass(frozen=True)
class PointCloudInstance:
    """Segmented point cloud in camera coordinates, measured in meters."""

    class_name: str
    instance_id: str
    points_xyz: np.ndarray
    colors_rgb: np.ndarray | None = None
    side: str | None = None

    def __post_init__(self) -> None:
        if self.points_xyz.ndim != 2 or self.points_xyz.shape[1] != 3:
            raise ValueError(f"points_xyz must have shape Nx3, got {self.points_xyz.shape}")
        if self.colors_rgb is not None:
            if self.colors_rgb.shape != self.points_xyz.shape:
                raise ValueError("colors_rgb must have the same shape as points_xyz.")


@dataclass(frozen=True)
class NormalizationTransform:
    """Metadata for centered/scaled normalized point clouds."""

    centroid: np.ndarray
    scale: float

    def denormalize(self, points: np.ndarray) -> np.ndarray:
        """Recover metric camera-coordinate points from normalized points."""

        return points * self.scale + self.centroid


FeatureMap = Mapping[str, np.ndarray]


@dataclass(frozen=True)
class PipelineResult:
    """Complete inspectable result for one RGB-D pipeline step."""

    rgb_frame: np.ndarray
    depth: np.ndarray
    segmentation: SegmentationResult
    raw_point_clouds: tuple[PointCloudInstance, ...]
    processed_point_clouds: tuple[PointCloudInstance, ...]
    features: FeatureMap
    normalization: Mapping[str, NormalizationTransform] = field(default_factory=dict)
