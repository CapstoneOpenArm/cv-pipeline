"""Visualization utilities for segmentation results."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from cv_pipeline.data_models import SegmentationResult

_PALETTE = np.array(
    [
        [230, 25, 75],
        [60, 180, 75],
        [0, 130, 200],
        [245, 130, 48],
        [145, 30, 180],
        [70, 240, 240],
        [240, 50, 230],
        [210, 245, 60],
    ],
    dtype=np.uint8,
)


def color_for_index(index: int) -> np.ndarray:
    """Return a deterministic RGB color for an instance index."""

    return _PALETTE[index % len(_PALETTE)]


def make_segmentation_overlay(
    image_rgb: np.ndarray,
    result: SegmentationResult,
    *,
    alpha: float = 0.45,
) -> np.ndarray:
    """Create an RGB overlay with colored masks and instance labels."""

    if image_rgb.shape[:2] != result.image_shape:
        raise ValueError("Image shape must match segmentation result.")

    overlay = image_rgb.copy()
    for index, instance in enumerate(result.instances):
        color = color_for_index(index)
        overlay[instance.mask] = (
            (1.0 - alpha) * overlay[instance.mask].astype(np.float32)
            + alpha * color.astype(np.float32)
        ).astype(np.uint8)

        ys, xs = np.nonzero(instance.mask)
        if len(xs) > 0:
            label = f"{instance.instance_id} {instance.confidence:.2f}"
            x, y = int(xs.min()), int(ys.min())
            cv2.putText(
                overlay,
                label,
                (x, max(y - 6, 16)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                tuple(int(c) for c in color.tolist()),
                2,
                lineType=cv2.LINE_AA,
            )
    return overlay


def mask_to_uint8(mask: np.ndarray) -> np.ndarray:
    """Convert a boolean mask to a 0/255 uint8 image."""

    return (mask.astype(np.uint8) * 255)


def show_segmentation(
    image_rgb: np.ndarray,
    result: SegmentationResult,
    *,
    show_masks: bool = False,
    window_name: str = "segmentation",
) -> None:
    """Display original image, overlay, and optionally individual masks."""

    overlay_rgb = make_segmentation_overlay(image_rgb, result)
    cv2.imshow(f"{window_name}: original", cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
    cv2.imshow(f"{window_name}: overlay", cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR))

    if show_masks:
        for instance in result.instances:
            cv2.imshow(f"{window_name}: {instance.instance_id}", mask_to_uint8(instance.mask))


def save_segmentation_debug(
    image_rgb: np.ndarray,
    result: SegmentationResult,
    output_dir: str | Path,
) -> None:
    """Save RGB input, overlay, and each individual mask."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    overlay_rgb = make_segmentation_overlay(image_rgb, result)
    cv2.imwrite(str(output_path / "rgb.png"), cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(
        str(output_path / "segmentation_overlay.png"),
        cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR),
    )
    for instance in result.instances:
        cv2.imwrite(str(output_path / f"{instance.instance_id}_mask.png"), mask_to_uint8(instance.mask))
