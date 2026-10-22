"""Composable point-cloud preprocessing functions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cv_pipeline.data_models import NormalizationTransform


@dataclass(frozen=True)
class PointCloudStats:
    """Human-readable summary of an Nx3 point cloud."""

    count: int
    centroid: np.ndarray
    xyz_min: np.ndarray
    xyz_max: np.ndarray
    dimensions: np.ndarray

    def to_dict(self) -> dict[str, object]:
        return {
            "count": self.count,
            "centroid": self.centroid.tolist(),
            "xyz_min": self.xyz_min.tolist(),
            "xyz_max": self.xyz_max.tolist(),
            "dimensions": self.dimensions.tolist(),
        }


def validate_points(points: np.ndarray) -> None:
    """Validate a point cloud shape."""

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"Point cloud must have shape Nx3, got {points.shape}")


def remove_invalid_points(points: np.ndarray) -> np.ndarray:
    """Remove rows containing NaN or Inf."""

    validate_points(points)
    valid = np.all(np.isfinite(points), axis=1)
    return points[valid].astype(np.float32, copy=False)


def point_cloud_stats(points: np.ndarray) -> PointCloudStats:
    """Compute count, centroid, bounds, and dimensions."""

    validate_points(points)
    if len(points) == 0:
        nan = np.full(3, np.nan, dtype=np.float32)
        return PointCloudStats(0, nan.copy(), nan.copy(), nan.copy(), nan.copy())

    xyz_min = np.min(points, axis=0).astype(np.float32)
    xyz_max = np.max(points, axis=0).astype(np.float32)
    centroid = np.mean(points, axis=0).astype(np.float32)
    return PointCloudStats(
        count=int(len(points)),
        centroid=centroid,
        xyz_min=xyz_min,
        xyz_max=xyz_max,
        dimensions=(xyz_max - xyz_min).astype(np.float32),
    )


def random_sample_points(
    points: np.ndarray,
    n: int,
    *,
    replace: bool = False,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Randomly sample up to n points."""

    validate_points(points)
    if n <= 0:
        raise ValueError("n must be positive.")
    if len(points) == 0:
        return np.empty((0, 3), dtype=np.float32)
    rng = rng or np.random.default_rng()
    if len(points) < n and not replace:
        return points.astype(np.float32, copy=True)
    indices = rng.choice(len(points), size=n, replace=replace or len(points) < n)
    return points[indices].astype(np.float32, copy=True)


def sample_fixed_size(
    points: np.ndarray,
    n: int,
    *,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Return exactly n points, sampling with replacement when necessary."""

    validate_points(points)
    if n <= 0:
        raise ValueError("n must be positive.")
    if len(points) == 0:
        return np.zeros((n, 3), dtype=np.float32)
    rng = rng or np.random.default_rng()
    indices = rng.choice(len(points), size=n, replace=len(points) < n)
    return points[indices].astype(np.float32, copy=True)


def farthest_point_sample(points: np.ndarray, n: int, *, start_index: int = 0) -> np.ndarray:
    """Simple CPU farthest-point sampling for small research point clouds."""

    validate_points(points)
    if n <= 0:
        raise ValueError("n must be positive.")
    if len(points) == 0:
        return np.empty((0, 3), dtype=np.float32)
    if n >= len(points):
        return points.astype(np.float32, copy=True)

    sampled = np.empty(n, dtype=np.int64)
    sampled[0] = int(np.clip(start_index, 0, len(points) - 1))
    distances = np.full(len(points), np.inf, dtype=np.float32)

    for i in range(1, n):
        last_point = points[sampled[i - 1]]
        distances = np.minimum(distances, np.sum((points - last_point) ** 2, axis=1))
        sampled[i] = int(np.argmax(distances))

    return points[sampled].astype(np.float32, copy=True)


def centroid(points: np.ndarray) -> np.ndarray:
    """Return the point cloud centroid."""

    validate_points(points)
    if len(points) == 0:
        return np.full(3, np.nan, dtype=np.float32)
    return np.mean(points, axis=0).astype(np.float32)


def center_points(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Center points at their centroid and return (centered, centroid)."""

    center = centroid(points)
    if np.any(np.isnan(center)):
        return points.astype(np.float32, copy=True), center
    return (points - center).astype(np.float32), center


def normalize_points(points: np.ndarray) -> tuple[np.ndarray, NormalizationTransform]:
    """Center and scale points by maximum radius, preserving transform metadata."""

    validate_points(points)
    if len(points) == 0:
        transform = NormalizationTransform(np.zeros(3, dtype=np.float32), 1.0)
        return points.astype(np.float32, copy=True), transform

    centered, center = center_points(points)
    scale = float(np.max(np.linalg.norm(centered, axis=1)))
    if scale <= 0 or not np.isfinite(scale):
        scale = 1.0
    normalized = (centered / scale).astype(np.float32)
    return normalized, NormalizationTransform(center, scale)


def voxel_downsample(points: np.ndarray, voxel_size: float) -> np.ndarray:
    """Downsample by retaining one centroid per voxel."""

    validate_points(points)
    if voxel_size <= 0:
        raise ValueError("voxel_size must be positive.")
    if len(points) == 0:
        return points.astype(np.float32, copy=True)

    voxel_indices = np.floor(points / voxel_size).astype(np.int64)
    unique, inverse = np.unique(voxel_indices, axis=0, return_inverse=True)
    downsampled = np.zeros((len(unique), 3), dtype=np.float32)
    for i in range(len(unique)):
        downsampled[i] = np.mean(points[inverse == i], axis=0)
    return downsampled


def preprocessing_summary(raw: np.ndarray, processed: np.ndarray) -> dict[str, object]:
    """Summarize before/after preprocessing for inspection."""

    raw_stats = point_cloud_stats(raw)
    processed_stats = point_cloud_stats(processed)
    return {
        "raw": raw_stats.to_dict(),
        "processed": processed_stats.to_dict(),
        "removed_points": raw_stats.count - processed_stats.count,
    }
