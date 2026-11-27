"""Single-file RGB-D computer-vision pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np


# Fixed camera metadata for the ROS frame contract.
WIDTH = 848
HEIGHT = 480
DEPTH_SCALE_TO_METERS = 0.0010000000474974513
# Incoming arrays are already in the rotated camera image frame.
INPUT_ARRAYS_ARE_ROTATED_180 = True
INPUT_COLOR_ORDER = "BGR"
FX = 607.1992
FY = 607.0305
# Original calibration principal point transformed to the rotated image.
CX = WIDTH - 1 - 311.3200
CY = HEIGHT - 1 - 250.4670
SEGMENTATION_CLASSES = {"hand", "tray", "object"}
USE_DEPTH_DISCONTINUITY_REFINEMENT = True
USE_MANUAL_MASKS = True
MANUAL_MASK_PATH = Path("manual_masks_000330.npz")
CAMERA_ROLL_DEG = -135.0
CAMERA_PITCH_DEG = 0.0
CAMERA_YAW_DEG = -90.0
CAMERA_TX_M = 0.036
CAMERA_TY_M = -0.0345
CAMERA_TZ_M = 0.626
TRAY_THICKNESS_M = 0.020


# -----------------------------------------------------------------------------
# Single-frame input handling
# -----------------------------------------------------------------------------


def load_segmentation_model(model_path: str | Path, device: str = "cpu") -> Any:
    """Load the YOLO segmentation model once for repeated frame processing."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError(
            "Install ultralytics before loading the segmentation model."
        ) from exc

    model = YOLO(str(model_path))
    model.to(device)
    return model


def segment_frame(
    rgb: np.ndarray,
    model: Any,
    confidence_threshold: float = 0.25,
) -> dict[str, Any]:
    """Create grouped instance masks for one prepared RGB frame.

    Returns lists for hands and objects. The tray value is either the
    highest-confidence tray instance or ``None`` when no tray is detected.
    Every mask has shape ``(HEIGHT, WIDTH)`` and dtype ``bool``.
    """
    if rgb.shape != (HEIGHT, WIDTH, 3) or rgb.dtype != np.uint8:
        raise ValueError(
            f"Expected RGB uint8 image with shape {(HEIGHT, WIDTH, 3)}, "
            f"got shape={rgb.shape}, dtype={rgb.dtype}."
        )

    results = model.predict(
        source=rgb,
        conf=confidence_threshold,
        imgsz=640,
        verbose=False,
    )
    result = results[0]
    grouped: dict[str, Any] = {"hands": [], "tray": None, "objects": []}

    if result.masks is None or result.boxes is None:
        return grouped

    masks = result.masks.data.cpu().numpy()
    class_ids = result.boxes.cls.cpu().numpy().astype(int)
    confidences = result.boxes.conf.cpu().numpy().astype(float)
    names = result.names
    instance_counts = {"hand": 0, "tray": 0, "object": 0}

    for mask, class_id, confidence in zip(masks, class_ids, confidences):
        class_name = str(names[int(class_id)])
        if class_name not in SEGMENTATION_CLASSES:
            continue

        mask = cv2.resize(
            mask.astype(np.float32),
            (WIDTH, HEIGHT),
            interpolation=cv2.INTER_NEAREST,
        ) >= 0.5
        instance_id = f"{class_name}_{instance_counts[class_name]}"
        instance_counts[class_name] += 1
        instance = {
            "instance_id": instance_id,
            "mask": mask,
            "confidence": float(confidence),
        }

        if class_name == "hand":
            grouped["hands"].append(instance)
        elif class_name == "object":
            grouped["objects"].append(instance)
        elif grouped["tray"] is None or confidence > grouped["tray"]["confidence"]:
            grouped["tray"] = instance

    return grouped


def load_manual_segmentation(mask_path: str | Path) -> dict[str, Any]:
    """Load manually drawn instance masks in the same format as YOLO output."""
    grouped: dict[str, Any] = {"hands": [], "tray": None, "objects": []}
    with np.load(mask_path) as masks:
        for instance_id in masks.files:
            mask = masks[instance_id].astype(bool, copy=False)
            if mask.shape != (HEIGHT, WIDTH):
                raise ValueError(
                    f"Mask {instance_id} has shape {mask.shape}; "
                    f"expected {(HEIGHT, WIDTH)}."
                )
            instance = {
                "instance_id": instance_id,
                "mask": mask,
                "confidence": 1.0,
            }
            if instance_id.startswith("hand_"):
                grouped["hands"].append(instance)
            elif instance_id.startswith("object_"):
                grouped["objects"].append(instance)
            elif instance_id.startswith("tray_"):
                grouped["tray"] = instance
    return grouped

def process_frame(
    rgb: np.ndarray,
    depth: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Prepare one aligned RGB-D frame received from ROS.

    Args:
        rgb: One incoming color frame with shape ``(480, 848, 3)`` and dtype
            ``uint8``. The current source sends BGR channel order.
        depth: One aligned raw depth frame with shape ``(480, 848)`` and
            dtype ``uint16``. Values use the configured camera depth scale.
    Returns:
        ``(rgb, depth_meters)`` in the rotated camera image orientation. The
        returned color array is canonical RGB ``uint8`` and the depth result
        is ``float32`` in meters.
    """
    expected_image_shape = (HEIGHT, WIDTH)

    if rgb.shape != (*expected_image_shape, 3):
        raise ValueError(
            f"Expected RGB shape {(*expected_image_shape, 3)}, got {rgb.shape}."
        )
    if rgb.dtype != np.uint8:
        raise ValueError(f"Expected RGB dtype uint8, got {rgb.dtype}.")
    if depth.shape != expected_image_shape:
        raise ValueError(
            f"Expected depth shape {expected_image_shape}, got {depth.shape}."
        )
    if depth.dtype != np.uint16:
        raise ValueError(f"Expected depth dtype uint16, got {depth.dtype}.")

    if INPUT_COLOR_ORDER == "BGR":
        rgb = rgb[..., ::-1].copy()

    depth_meters = depth.astype(np.float32) * DEPTH_SCALE_TO_METERS
    return rgb, depth_meters


def depth_to_point_cloud(
    depth_meters: np.ndarray,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Back-project aligned depth pixels into the virtual camera frame.

    The input depth is aligned to the received rotated color image. The
    adjusted color intrinsics are therefore used directly. Returned points
    have shape ``(N, 3)`` and columns ``[Xc, Yc, Zc]`` in meters, where +Xc
    points right, +Yc points down, and +Zc points forward.

    Invalid depth values (zero, NaN, and infinity) are excluded. When a mask
    is supplied, only valid pixels inside the mask are projected.
    """
    expected_shape = (HEIGHT, WIDTH)
    if depth_meters.shape != expected_shape:
        raise ValueError(
            f"Expected depth shape {expected_shape}, got {depth_meters.shape}."
        )
    if not np.issubdtype(depth_meters.dtype, np.floating):
        raise ValueError(
            f"Expected depth in floating-point meters, got {depth_meters.dtype}."
        )

    valid = np.isfinite(depth_meters) & (depth_meters > 0.0)
    if mask is not None:
        if mask.shape != expected_shape:
            raise ValueError(
                f"Expected mask shape {expected_shape}, got {mask.shape}."
            )
        valid &= mask.astype(bool, copy=False)

    v, u = np.nonzero(valid)
    z = depth_meters[v, u].astype(np.float32, copy=False)
    x = (u.astype(np.float32) - CX) * z / FX
    y = (v.astype(np.float32) - CY) * z / FY
    return np.column_stack((x, y, z)).astype(np.float32, copy=False)


def camera_to_robot_transform(
    roll_deg: float = CAMERA_ROLL_DEG,
    pitch_deg: float = CAMERA_PITCH_DEG,
    yaw_deg: float = CAMERA_YAW_DEG,
    tx_m: float = CAMERA_TX_M,
    ty_m: float = CAMERA_TY_M,
    tz_m: float = CAMERA_TZ_M,
) -> np.ndarray:
    """Build a 4x4 transform from the camera frame to the robot base frame."""
    roll, pitch, yaw = np.deg2rad([roll_deg, pitch_deg, yaw_deg])

    rx = np.array([
        [1.0, 0.0, 0.0],
        [0.0, np.cos(roll), -np.sin(roll)],
        [0.0, np.sin(roll), np.cos(roll)],
    ])
    ry = np.array([
        [np.cos(pitch), 0.0, np.sin(pitch)],
        [0.0, 1.0, 0.0],
        [-np.sin(pitch), 0.0, np.cos(pitch)],
    ])
    rz = np.array([
        [np.cos(yaw), -np.sin(yaw), 0.0],
        [np.sin(yaw), np.cos(yaw), 0.0],
        [0.0, 0.0, 1.0],
    ])

    rotation = rz @ ry @ rx
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6):
        raise ValueError("Camera-to-robot rotation is not orthonormal.")
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-6):
        raise ValueError("Camera-to-robot rotation must have determinant +1.")

    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = [tx_m, ty_m, tz_m]
    return transform


def transform_points(
    points_camera: np.ndarray,
    camera_to_robot: np.ndarray,
) -> np.ndarray:
    """Transform an Nx3 camera point cloud into robot coordinates."""
    if points_camera.ndim != 2 or points_camera.shape[1] != 3:
        raise ValueError(f"Expected points with shape Nx3, got {points_camera.shape}.")
    if camera_to_robot.shape != (4, 4):
        raise ValueError("camera_to_robot must have shape 4x4.")

    rotation = camera_to_robot[:3, :3]
    translation = camera_to_robot[:3, 3]
    return (points_camera @ rotation.T + translation).astype(np.float32)

# not in use
def transform_direction(
    direction_camera: np.ndarray,
    camera_to_robot: np.ndarray,
) -> np.ndarray:
    """Rotate a camera-frame direction into robot coordinates."""
    if direction_camera.shape != (3,):
        raise ValueError(
            f"Expected one direction with shape (3,), got {direction_camera.shape}."
        )
    direction_robot = camera_to_robot[:3, :3] @ direction_camera
    return direction_robot.astype(np.float32)


def fit_plane_ransac(
    points: np.ndarray,
    distance_threshold_m: float = 0.01,
    iterations: int = 200,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a plane and return ``(point_on_plane, unit_normal)``."""
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3:
        raise ValueError("At least three Nx3 points are required to fit a plane.")
    if distance_threshold_m <= 0.0 or iterations < 1:
        raise ValueError("Plane threshold must be positive and iterations >= 1.")

    rng = np.random.default_rng(0)
    best_inliers = np.zeros(len(points), dtype=bool)
    for _ in range(iterations):
        sample = points[rng.choice(len(points), size=3, replace=False)]
        normal = np.cross(sample[1] - sample[0], sample[2] - sample[0])
        normal_length = np.linalg.norm(normal)
        if normal_length == 0.0:
            continue
        normal /= normal_length
        distances = np.abs((points - sample[0]) @ normal)
        inliers = distances <= distance_threshold_m
        if inliers.sum() > best_inliers.sum():
            best_inliers = inliers

    if best_inliers.sum() < 3:
        raise ValueError("Could not find a valid tray plane.")

    plane_points = points[best_inliers]
    plane_point = plane_points.mean(axis=0)
    _, _, vh = np.linalg.svd(plane_points - plane_point, full_matrices=False)
    normal = vh[-1]
    normal /= np.linalg.norm(normal)
    return plane_point.astype(np.float32), normal.astype(np.float32)


def estimate_tray_geometry(
    tray_points_robot: np.ndarray,
    thickness_m: float,
    plane_distance_threshold_m: float = 0.01,
) -> dict[str, Any]:
    """Estimate an oriented rectangular tray representation in robot frame."""
    if thickness_m <= 0.0:
        raise ValueError("Tray thickness must be positive.")

    plane_point, normal = fit_plane_ransac(
        tray_points_robot,
        distance_threshold_m=plane_distance_threshold_m,
    )
    # The tray normal points upward in the robot frame.
    if normal[2] < 0.0:
        normal = -normal

    reference = np.eye(3)[np.argmin(np.abs(normal))]
    longitudinal_basis = np.cross(normal, reference)
    longitudinal_basis /= np.linalg.norm(longitudinal_basis)
    lateral_basis = np.cross(normal, longitudinal_basis)

    projected = tray_points_robot - plane_point
    coordinates = np.column_stack((
        projected @ longitudinal_basis,
        projected @ lateral_basis,
    )).astype(np.float32)
    rectangle = cv2.minAreaRect(coordinates)
    (center_2d, (size_a, size_b), _angle) = rectangle
    corners_2d = cv2.boxPoints(rectangle)
    corners_3d = (
        plane_point
        + corners_2d[:, [0]] * longitudinal_basis
        + corners_2d[:, [1]] * lateral_basis
    )

    edge_vectors = np.roll(corners_3d, -1, axis=0) - corners_3d
    edge_lengths = np.linalg.norm(edge_vectors, axis=1)
    longest_edge_index = int(np.argmax(edge_lengths))
    length = float(edge_lengths[longest_edge_index])
    width = float(np.min(edge_lengths))
    edge = edge_vectors[longest_edge_index]
    longitudinal = edge / np.linalg.norm(edge)
    if np.dot(longitudinal, longitudinal_basis) < 0.0:
        longitudinal = -longitudinal

    center = plane_point + np.array(center_2d[0]) * longitudinal_basis
    center += np.array(center_2d[1]) * lateral_basis
    nearest_indices = np.argsort(np.linalg.norm(corners_3d, axis=1))[:2]

    return {
        "center": center.astype(np.float32),
        "length": length,
        "width": width,
        "thickness": float(thickness_m),
        "normal": normal.astype(np.float32),
        "longitudinal": longitudinal.astype(np.float32),
        "nearest_vertices": corners_3d[nearest_indices].astype(np.float32),
        "corners": corners_3d.astype(np.float32),
    }


def detect_hand_occlusion(
    hand_mask: np.ndarray,
    tray_mask: np.ndarray | None,
    hand_points_robot: np.ndarray,
    tray_geometry: dict[str, Any] | None,
    plane_proximity_threshold_m: float = 0.05,
) -> bool:
    """Detect likely tray occlusion from mask contact and tray-plane proximity."""
    if tray_mask is None or tray_geometry is None:
        return False
    if hand_mask.shape != (HEIGHT, WIDTH) or tray_mask.shape != (HEIGHT, WIDTH):
        raise ValueError("Hand and tray masks must match the image dimensions.")
    if hand_points_robot.ndim != 2 or hand_points_robot.shape[1] != 3:
        raise ValueError("Hand points must have shape Nx3.")
    if len(hand_points_robot) == 0:
        return False
    if plane_proximity_threshold_m <= 0.0:
        raise ValueError("plane_proximity_threshold_m must be positive.")

    hand = hand_mask.astype(bool, copy=False)
    tray = tray_mask.astype(bool, copy=False)
    hand_neighborhood = cv2.dilate(hand.astype(np.uint8), np.ones((7, 7), np.uint8))
    masks_overlap = np.any(hand_neighborhood.astype(bool) & tray)

    if not masks_overlap:
        return False

    distances = np.abs(
        (hand_points_robot - tray_geometry["center"]) @ tray_geometry["normal"]
    )
    return float(np.min(distances)) <= plane_proximity_threshold_m


def estimate_hand_geometry(
    hand_points_robot: np.ndarray,
    hand_mask: np.ndarray,
    tray_mask: np.ndarray | None,
    tray_geometry: dict[str, Any] | None,
    safety_margin_m: float = 0.02,
    occlusion_offset_m: float = 0.05,
) -> dict[str, Any]:
    """Estimate one hand as a sphere in robot coordinates.

    For an occluded hand, the visible centroid is projected onto the tray
    plane, shifted toward the tray center, and assigned a fixed 10 cm radius.
    """
    if hand_points_robot.ndim != 2 or hand_points_robot.shape[1] != 3:
        raise ValueError("Hand points must have shape Nx3.")
    if len(hand_points_robot) == 0:
        raise ValueError("Cannot estimate a hand sphere from zero points.")
    if safety_margin_m < 0.0 or occlusion_offset_m < 0.0:
        raise ValueError("Hand margins must be non-negative.")

    visible_center = hand_points_robot.mean(axis=0)
    occluded = detect_hand_occlusion(
        hand_mask,
        tray_mask,
        hand_points_robot,
        tray_geometry,
    )
    center = visible_center.copy()

    if occluded and tray_geometry is not None:
        normal = tray_geometry["normal"]

        # First project the visible centroid onto the estimated tray plane.
        signed_distance = np.dot(
            visible_center - tray_geometry["center"],
            normal,
        )
        center = visible_center - signed_distance * normal

        # Then move 5 cm toward the tray center while staying on the plane.
        inward = tray_geometry["center"] - center
        inward -= np.dot(inward, normal) * normal
        inward_length = np.linalg.norm(inward)
        if inward_length > 0.0:
            center += inward / inward_length * occlusion_offset_m

        radius = 0.10
    else:
        observed_radius = np.max(
            np.linalg.norm(hand_points_robot - center, axis=1)
        )
        radius = float(observed_radius + safety_margin_m)

    return {
        "center": center.astype(np.float32),
        "radius": radius,
        "occluded": occluded,
    }


def remove_statistical_outliers(
    points: np.ndarray,
    neighbor_count: int = 8,
    standard_deviation_ratio: float = 2.0,
) -> np.ndarray:
    """Remove isolated points using a KD-tree neighborhood search.

    The previous implementation built a full pairwise distance matrix, which
    required O(N^2) memory and computation. Open3D's implementation uses a
    spatial search structure and avoids comparing every point with every
    other point.
    """
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Points must have shape Nx3.")
    if len(points) <= neighbor_count:
        return points.copy()
    if neighbor_count < 1 or standard_deviation_ratio < 0.0:
        raise ValueError("Invalid statistical outlier parameters.")

    try:
        import open3d as o3d
    except ImportError as exc:
        raise ImportError(
            "Statistical outlier removal requires open3d. "
            "Install it with: python -m pip install open3d"
        ) from exc

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points.astype(np.float64, copy=False))
    filtered_cloud, _indices = cloud.remove_statistical_outlier(
        nb_neighbors=neighbor_count,
        std_ratio=standard_deviation_ratio,
    )
    return np.asarray(filtered_cloud.points, dtype=np.float32)


def estimate_object_geometry(
    object_points_robot: np.ndarray,
    tray_geometry: dict[str, Any],
    outlier_neighbor_count: int = 8,
    outlier_standard_deviation_ratio: float = 2.0,
) -> dict[str, Any]:
    """Estimate one object as a rectangular prism in robot coordinates."""
    filtered = remove_statistical_outliers(
        object_points_robot,
        neighbor_count=outlier_neighbor_count,
        standard_deviation_ratio=outlier_standard_deviation_ratio,
    )
    if len(filtered) < 3:
        raise ValueError("Not enough object points after outlier removal.")

    plane_point = tray_geometry["center"]
    normal = tray_geometry["normal"]
    longitudinal_basis = tray_geometry["longitudinal"]
    lateral_basis = np.cross(normal, longitudinal_basis)
    lateral_basis /= np.linalg.norm(lateral_basis)

    signed_heights = (filtered - plane_point) @ normal
    # Depth noise and a small tray-plane fitting error can place a few object
    # points slightly below the reference plane. Treat those points as lying
    # on the object base instead of allowing negative object heights.
    base_heights = np.maximum(signed_heights, 0.0)
    height = float(np.max(base_heights))
    if height <= 0.0:
        raise ValueError("Object points do not extend above the tray plane.")

    projected = filtered - signed_heights[:, None] * normal
    relative = projected - plane_point
    footprint_coordinates = np.column_stack((
        relative @ longitudinal_basis,
        relative @ lateral_basis,
    )).astype(np.float32)
    rectangle = cv2.minAreaRect(footprint_coordinates)
    (center_2d, (size_a, size_b), _angle) = rectangle
    corners_2d = cv2.boxPoints(rectangle)

    edge_vectors_2d = np.roll(corners_2d, -1, axis=0) - corners_2d
    edge_lengths = np.linalg.norm(edge_vectors_2d, axis=1)
    longest_edge_index = int(np.argmax(edge_lengths))
    length = float(edge_lengths[longest_edge_index])
    width = float(np.min(edge_lengths))
    edge = edge_vectors_2d[longest_edge_index]
    edge_3d = edge[0] * longitudinal_basis + edge[1] * lateral_basis
    longitudinal = edge_3d / np.linalg.norm(edge_3d)
    if np.dot(edge_3d, longitudinal_basis) < 0.0:
        longitudinal = -longitudinal

    footprint_center = (
        plane_point
        + float(center_2d[0]) * longitudinal_basis
        + float(center_2d[1]) * lateral_basis
    )
    center = footprint_center + 0.5 * height * normal

    return {
        "center": center.astype(np.float32),
        "length": length,
        "width": width,
        "height": height,
        "longitudinal": longitudinal.astype(np.float32),
        "filtered_point_count": int(len(filtered)),
    }


def build_structured_geometry_output(
    tray_geometry: dict[str, Any] | None,
    hand_geometries: list[dict[str, Any]],
    object_geometries: list[dict[str, Any]],
) -> dict[str, Any]:
    """Convert estimated geometry into the interface sent to the RL module.

    All values are JSON-compatible Python values and all spatial quantities
    are in the robot coordinate frame and meters. Missing geometry is omitted
    from the result rather than represented by placeholder values.

    {
    "hands": [
        {
            "center": [x, y, z],
            "radius": radius
        }
    ],
    "tray": {
        "center": [x, y, z],
        "length": length,
        "width": width,
        "thickness": thickness,
        "normal": [x, y, z],
        "longitudinal": [x, y, z],
        "nearest_vertices": [[x, y, z], [x, y, z]]
    },
    "objects": [
        {
            "center": [x, y, z],
            "length": length,
            "width": width,
            "height": height,
            "longitudinal": [x, y, z]
        }
    ]
}
    """
    output: dict[str, Any] = {
        "hands": [],
        "tray": None,
        "objects": [],
    }

    for hand in hand_geometries:
        output["hands"].append({
            "center": np.asarray(hand["center"], dtype=float).tolist(),
            "radius": float(hand["radius"]),
        })

    if tray_geometry is not None:
        output["tray"] = {
            "center": np.asarray(tray_geometry["center"], dtype=float).tolist(),
            "length": float(tray_geometry["length"]),
            "width": float(tray_geometry["width"]),
            "thickness": float(tray_geometry["thickness"]),
            "normal": np.asarray(tray_geometry["normal"], dtype=float).tolist(),
            "longitudinal": np.asarray(
                tray_geometry["longitudinal"], dtype=float
            ).tolist(),
            "nearest_vertices": np.asarray(
                tray_geometry["nearest_vertices"], dtype=float
            ).tolist(),
        }

    for object_geometry in object_geometries:
        output["objects"].append({
            "center": np.asarray(
                object_geometry["center"], dtype=float
            ).tolist(),
            "length": float(object_geometry["length"]),
            "width": float(object_geometry["width"]),
            "height": float(object_geometry["height"]),
            "longitudinal": np.asarray(
                object_geometry["longitudinal"], dtype=float
            ).tolist(),
        })

    return output


def refine_mask_by_depth_discontinuity(
    depth_meters: np.ndarray,
    mask: np.ndarray,
    discontinuity_threshold_m: float = 0.03,
) -> np.ndarray:
    """Remove invalid and locally discontinuous depth pixels from a mask.

    A pixel is rejected when the local 3x3 depth range exceeds
    ``discontinuity_threshold_m``. This removes mask pixels that cross a
    foreground/background depth boundary before point-cloud generation.
    """
    expected_shape = (HEIGHT, WIDTH)
    if depth_meters.shape != expected_shape:
        raise ValueError(
            f"Expected depth shape {expected_shape}, got {depth_meters.shape}."
        )
    if mask.shape != expected_shape:
        raise ValueError(f"Expected mask shape {expected_shape}, got {mask.shape}.")
    if discontinuity_threshold_m <= 0.0:
        raise ValueError("discontinuity_threshold_m must be positive.")

    valid_depth = np.isfinite(depth_meters) & (depth_meters > 0.0)
    safe_depth = np.where(valid_depth, depth_meters, 0.0).astype(np.float32)
    local_min = cv2.erode(safe_depth, np.ones((3, 3), np.uint8))
    local_max = cv2.dilate(safe_depth, np.ones((3, 3), np.uint8))
    discontinuity = (local_max - local_min) > discontinuity_threshold_m

    return mask.astype(bool, copy=False) & valid_depth & ~discontinuity


def mask_for_point_cloud(
    depth_meters: np.ndarray,
    mask: np.ndarray,
    use_depth_refinement: bool = USE_DEPTH_DISCONTINUITY_REFINEMENT,
    keep_largest_component: bool = True,
) -> np.ndarray:
    """Refine a mask and optionally keep one connected instance region."""
    if use_depth_refinement:
        refined = refine_mask_by_depth_discontinuity(depth_meters, mask)
    else:
        refined = mask.astype(bool, copy=False)

    if not keep_largest_component:
        return refined

    component_count, labels, stats, _centroids = cv2.connectedComponentsWithStats(
        refined.astype(np.uint8),
        connectivity=8,
    )
    if component_count <= 1:
        return refined

    # Label 0 is the background. Keep the largest foreground component.
    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == largest_label

def load_frame(
    data_directory: str | Path,
    frame_number: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Load one raw RGB/depth frame pair for local testing.

    The dataset stores matching files such as ``color_000001.npy`` and
    ``depth_000001.npy`` under ``data_directory / "npy"``. This helper returns
    raw arrays so ``process_frame`` performs preparation exactly once.
    """
    if frame_number < 1:
        raise ValueError("frame_number must be one or greater.")

    data_directory = Path(data_directory)
    with (data_directory / "info.json").open("r", encoding="utf-8") as file:
        info: dict[str, Any] = json.load(file)

    frame_name = f"{frame_number:06d}"
    color_path = data_directory / "npy" / f"color_{frame_name}.npy"
    depth_path = data_directory / "npy" / f"depth_{frame_name}.npy"

    if not color_path.is_file():
        raise FileNotFoundError(f"RGB frame was not found: {color_path}")
    if not depth_path.is_file():
        raise FileNotFoundError(f"Depth frame was not found: {depth_path}")

    rgb = np.load(color_path)
    depth = np.load(depth_path)

    expected_shape = (int(info["height"]), int(info["width"]))
    if rgb.shape != (*expected_shape, 3):
        raise ValueError(
            f"Expected RGB shape {(*expected_shape, 3)}, got {rgb.shape}."
        )
    if depth.shape != expected_shape:
        raise ValueError(
            f"Expected depth shape {expected_shape}, got {depth.shape}."
        )

    return rgb, depth, info


if __name__ == "__main__":
    model_path = Path(
        r"C:\Users\user\Documents\Prim\2026\final-project"
        r"\cv-pipeline\yolov8n-seg.pt"
    )
    dataset = Path(
        r"C:\Users\user\Documents\Prim\2026\final-project"
        r"\848x480largeTrayWithObjectnArms"
    )
    raw_rgb, raw_depth, metadata = load_frame(dataset, frame_number=1)
    rgb_frame, depth_frame_meters = process_frame(raw_rgb, raw_depth)

    if USE_MANUAL_MASKS:
        segmentation = load_manual_segmentation(MANUAL_MASK_PATH)
    else:
        model = load_segmentation_model(model_path)
        segmentation = segment_frame(rgb_frame, model)

    point_clouds: dict[str, Any] = {
        "hands": [],
        "tray": None,
        "objects": [],
    }

    for hand in segmentation["hands"]:
        refined_mask = mask_for_point_cloud(
            depth_frame_meters,
            hand["mask"],
        )
        point_clouds["hands"].append({
            "instance_id": hand["instance_id"],
            "points": depth_to_point_cloud(depth_frame_meters, refined_mask),
        })

    if segmentation["tray"] is not None:
        tray = segmentation["tray"]
        refined_mask = mask_for_point_cloud(
            depth_frame_meters,
            tray["mask"],
        )
        point_clouds["tray"] = {
            "instance_id": tray["instance_id"],
            "points": depth_to_point_cloud(depth_frame_meters, refined_mask),
        }

    for object_instance in segmentation["objects"]:
        refined_mask = mask_for_point_cloud(
            depth_frame_meters,
            object_instance["mask"],
        )
        point_clouds["objects"].append({
            "instance_id": object_instance["instance_id"],
            "points": depth_to_point_cloud(
                depth_frame_meters,
                refined_mask,
            ),
        })

    camera_to_robot = camera_to_robot_transform()
    robot_point_clouds: dict[str, Any] = {
        "hands": [],
        "tray": None,
        "objects": [],
    }
    for hand in point_clouds["hands"]:
        robot_point_clouds["hands"].append({
            "instance_id": hand["instance_id"],
            "points": transform_points(hand["points"], camera_to_robot),
        })
    if point_clouds["tray"] is not None:
        robot_point_clouds["tray"] = {
            "instance_id": point_clouds["tray"]["instance_id"],
            "points": transform_points(
                point_clouds["tray"]["points"],
                camera_to_robot,
            ),
        }
    for object_instance in point_clouds["objects"]:
        robot_point_clouds["objects"].append({
            "instance_id": object_instance["instance_id"],
            "points": transform_points(
                object_instance["points"],
                camera_to_robot,
            ),
        })

    tray_geometry = None
    if robot_point_clouds["tray"] is not None:
        tray_geometry = estimate_tray_geometry(
            robot_point_clouds["tray"]["points"],
            thickness_m=TRAY_THICKNESS_M,
        )

    hand_geometries = []
    tray_mask = None if segmentation["tray"] is None else segmentation["tray"]["mask"]
    for hand, hand_cloud in zip(
        segmentation["hands"],
        robot_point_clouds["hands"],
    ):
        hand_geometries.append(
            estimate_hand_geometry(
                hand_cloud["points"],
                hand["mask"],
                tray_mask,
                tray_geometry,
            )
        )

    object_geometries = []
    if tray_geometry is not None:
        for object_cloud in robot_point_clouds["objects"]:
            object_geometries.append(
                estimate_object_geometry(
                    object_cloud["points"],
                    tray_geometry,
                )
            )

    structured_geometry = build_structured_geometry_output(
        tray_geometry=tray_geometry,
        hand_geometries=hand_geometries,
        object_geometries=object_geometries,
    )

    print(f"RGB: shape={rgb_frame.shape}, dtype={rgb_frame.dtype}")
    print(
        "Depth: "
        f"shape={depth_frame_meters.shape}, "
        f"dtype={depth_frame_meters.dtype}, units=meters"
    )
    print(f"Input arrays already rotated: {INPUT_ARRAYS_ARE_ROTATED_180}")
    print(f"Intrinsics: fx={FX}, fy={FY}, cx={CX}, cy={CY}")
    print(f"Depth scale: {metadata['depth_scale']}")
    print(f"Detected hands: {len(point_clouds['hands'])}")
    print(f"Detected tray: {point_clouds['tray'] is not None}")
    print(f"Detected objects: {len(point_clouds['objects'])}")
    print(f"Camera-to-robot translation (m): {camera_to_robot[:3, 3]}")
    print(f"Tray geometry available: {tray_geometry is not None}")
    print(f"Hand geometries: {len(hand_geometries)}")
    print(f"Object geometries: {len(object_geometries)}")
    print("Structured geometry output:")
    print(json.dumps(structured_geometry, indent=2))

    from visualize_geometry import show_robot_frame_geometry

    show_robot_frame_geometry(
        robot_point_clouds=robot_point_clouds,
        tray_geometry=tray_geometry,
        hand_geometries=hand_geometries,
        object_geometries=object_geometries,
    )
