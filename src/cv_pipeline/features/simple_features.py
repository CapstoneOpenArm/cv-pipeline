"""Interpretable geometric point-cloud feature baseline."""

from __future__ import annotations

import numpy as np

from cv_pipeline.features.base import PointCloudEncoder
from cv_pipeline.pointcloud.preprocessing import point_cloud_stats, validate_points


class SimpleGeometricEncoder(PointCloudEncoder):
    """Encode point clouds using interpretable geometry statistics."""

    feature_names = (
        "centroid_x",
        "centroid_y",
        "centroid_z",
        "bbox_x",
        "bbox_y",
        "bbox_z",
        "std_x",
        "std_y",
        "std_z",
        "point_count",
        "principal_extent_0",
        "principal_extent_1",
        "principal_extent_2",
    )

    def encode(self, points: np.ndarray) -> np.ndarray:
        """Return a 13D feature vector for one Nx3 point cloud."""

        validate_points(points)
        if len(points) == 0:
            return np.zeros(len(self.feature_names), dtype=np.float32)

        stats = point_cloud_stats(points)
        std = np.std(points, axis=0).astype(np.float32)
        centered = points - stats.centroid
        covariance = np.cov(centered.T) if len(points) > 1 else np.zeros((3, 3), dtype=np.float32)
        eigenvalues = np.linalg.eigvalsh(covariance).astype(np.float32)
        principal_extents = np.sqrt(np.maximum(eigenvalues[::-1], 0.0)).astype(np.float32)

        return np.concatenate(
            [
                stats.centroid.astype(np.float32),
                stats.dimensions.astype(np.float32),
                std,
                np.array([float(len(points))], dtype=np.float32),
                principal_extents,
            ]
        ).astype(np.float32)
