"""Pure RGB-D back-projection functions."""

from __future__ import annotations

import numpy as np

from cv_pipeline.data_models import CameraIntrinsics, PointCloudInstance, RGBDFrame, SegmentationResult


def masked_depth_to_pointcloud(
    depth: np.ndarray,
    mask: np.ndarray,
    intrinsics: CameraIntrinsics,
    *,
    depth_min: float | None = None,
    depth_max: float | None = None,
) -> np.ndarray:
    """Back-project masked metric depth to camera-coordinate XYZ points.

    Input depth is HxW in meters. Output points are Nx3 in camera coordinates:
    X right, Y down, Z forward, all in meters.
    """

    if depth.ndim != 2:
        raise ValueError(f"Depth must have shape HxW, got {depth.shape}")
    if mask.shape != depth.shape:
        raise ValueError(f"Mask shape {mask.shape} must match depth shape {depth.shape}")
    if depth.shape != intrinsics.image_shape:
        raise ValueError(
            f"Depth shape {depth.shape} must match intrinsics image shape {intrinsics.image_shape}"
        )

    valid = mask.astype(bool) & np.isfinite(depth) & (depth > 0)
    if depth_min is not None:
        valid &= depth >= depth_min
    if depth_max is not None:
        valid &= depth <= depth_max

    rows, cols = np.nonzero(valid)
    z = depth[rows, cols].astype(np.float32)
    x = (cols.astype(np.float32) - float(intrinsics.cx)) * z / float(intrinsics.fx)
    y = (rows.astype(np.float32) - float(intrinsics.cy)) * z / float(intrinsics.fy)
    return np.column_stack((x, y, z)).astype(np.float32)


def segmented_point_clouds(
    frame: RGBDFrame,
    segmentation: SegmentationResult,
    *,
    depth_min: float | None = None,
    depth_max: float | None = None,
    include_colors: bool = True,
) -> tuple[PointCloudInstance, ...]:
    """Convert each segmentation mask into a separate point cloud."""

    if segmentation.image_shape != frame.depth.shape:
        raise ValueError("Segmentation shape must match RGB-D frame shape.")

    point_clouds: list[PointCloudInstance] = []
    for instance in segmentation.instances:
        points = masked_depth_to_pointcloud(
            frame.depth,
            instance.mask,
            frame.intrinsics,
            depth_min=depth_min,
            depth_max=depth_max,
        )
        colors = None
        if include_colors and len(points) > 0:
            valid = (
                instance.mask.astype(bool)
                & np.isfinite(frame.depth)
                & (frame.depth > 0)
            )
            if depth_min is not None:
                valid &= frame.depth >= depth_min
            if depth_max is not None:
                valid &= frame.depth <= depth_max
            colors = frame.rgb[valid].astype(np.float32) / 255.0

        point_clouds.append(
            PointCloudInstance(
                class_name=instance.class_name,
                instance_id=instance.instance_id,
                points_xyz=points,
                colors_rgb=colors,
                side=instance.side,
            )
        )

    return tuple(point_clouds)


def combined_labeled_cloud(point_clouds: tuple[PointCloudInstance, ...]) -> np.ndarray:
    """Create an optional Nx5 array: X, Y, Z, class_id, instance_id."""

    rows: list[np.ndarray] = []
    class_ids: dict[str, int] = {}
    for instance_index, cloud in enumerate(point_clouds):
        if cloud.class_name not in class_ids:
            class_ids[cloud.class_name] = len(class_ids)
        if len(cloud.points_xyz) == 0:
            continue
        labels = np.column_stack(
            (
                np.full(len(cloud.points_xyz), class_ids[cloud.class_name], dtype=np.float32),
                np.full(len(cloud.points_xyz), instance_index, dtype=np.float32),
            )
        )
        rows.append(np.column_stack((cloud.points_xyz, labels)))
    if not rows:
        return np.empty((0, 5), dtype=np.float32)
    return np.vstack(rows).astype(np.float32)
