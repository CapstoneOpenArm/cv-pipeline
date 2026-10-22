"""Depth-map inspection helpers."""

from __future__ import annotations

import cv2
import numpy as np


def depth_statistics(depth_m: np.ndarray) -> dict[str, float]:
    """Return human-readable depth validity and range statistics."""

    if depth_m.ndim != 2:
        raise ValueError(f"Depth must have shape HxW, got {depth_m.shape}")
    valid = np.isfinite(depth_m) & (depth_m > 0)
    if not np.any(valid):
        return {
            "min_valid_m": float("nan"),
            "max_valid_m": float("nan"),
            "invalid_percent": 100.0,
        }
    invalid_percent = 100.0 * (1.0 - float(np.count_nonzero(valid)) / float(depth_m.size))
    return {
        "min_valid_m": float(np.min(depth_m[valid])),
        "max_valid_m": float(np.max(depth_m[valid])),
        "invalid_percent": invalid_percent,
    }


def colorize_depth(
    depth_m: np.ndarray,
    *,
    depth_min: float | None = None,
    depth_max: float | None = None,
) -> np.ndarray:
    """Create an RGB color visualization without modifying metric depth."""

    if depth_m.ndim != 2:
        raise ValueError(f"Depth must have shape HxW, got {depth_m.shape}")

    valid = np.isfinite(depth_m) & (depth_m > 0)
    if depth_min is None:
        depth_min = float(np.min(depth_m[valid])) if np.any(valid) else 0.0
    if depth_max is None:
        depth_max = float(np.max(depth_m[valid])) if np.any(valid) else 1.0
    if depth_max <= depth_min:
        depth_max = depth_min + 1e-6

    normalized = np.zeros_like(depth_m, dtype=np.float32)
    normalized[valid] = np.clip((depth_m[valid] - depth_min) / (depth_max - depth_min), 0.0, 1.0)
    color_bgr = cv2.applyColorMap((normalized * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)
    color_rgb[~valid] = [0, 0, 0]
    return color_rgb


def masked_depth(depth_m: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Return a depth array where pixels outside the mask are invalidated."""

    if depth_m.shape != mask.shape:
        raise ValueError(f"Depth shape {depth_m.shape} and mask shape {mask.shape} must match.")
    result = depth_m.copy()
    result[~mask.astype(bool)] = 0.0
    return result
