"""Synthetic RGB-D frames for testing projection and pipeline architecture."""

from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

from cv_pipeline.data_models import CameraIntrinsics, RGBDFrame, SegmentationInstance, SegmentationResult
from cv_pipeline.sources.rgbd_base import RGBDSource


@dataclass(frozen=True)
class SyntheticSceneMasks:
    """Inspectable masks generated with the synthetic frame."""

    segmentation: SegmentationResult


class SyntheticRGBDSource(RGBDSource):
    """Generate a simple aligned RGB-D scene with two hands and one tray."""

    def __init__(
        self,
        intrinsics: CameraIntrinsics | None = None,
        *,
        width: int = 640,
        height: int = 480,
        background_depth_m: float = 1.5,
        tray_depth_m: float = 0.9,
        hand_depth_m: float = 0.75,
    ) -> None:
        self.intrinsics = intrinsics or CameraIntrinsics(
            fx=600.0,
            fy=600.0,
            cx=width / 2.0,
            cy=height / 2.0,
            width=width,
            height=height,
        )
        if self.intrinsics.width != width or self.intrinsics.height != height:
            raise ValueError("Synthetic source width/height must match intrinsics.")
        self.background_depth_m = background_depth_m
        self.tray_depth_m = tray_depth_m
        self.hand_depth_m = hand_depth_m
        self.last_masks: SyntheticSceneMasks | None = None

    def get_frame(self) -> RGBDFrame:
        """Return a deterministic synthetic RGB-D frame."""

        height, width = self.intrinsics.image_shape
        rgb = np.full((height, width, 3), [35, 45, 55], dtype=np.uint8)
        depth = np.full((height, width), self.background_depth_m, dtype=np.float32)

        tray_mask = np.zeros((height, width), dtype=bool)
        hand_0_mask = np.zeros_like(tray_mask)
        hand_1_mask = np.zeros_like(tray_mask)

        tray_top_left = (int(width * 0.28), int(height * 0.35))
        tray_bottom_right = (int(width * 0.72), int(height * 0.62))
        cv2.rectangle(tray_mask, tray_top_left, tray_bottom_right, 1, thickness=-1)

        cv2.ellipse(
            hand_0_mask,
            (int(width * 0.23), int(height * 0.49)),
            (int(width * 0.08), int(height * 0.10)),
            0,
            0,
            360,
            1,
            thickness=-1,
        )
        cv2.ellipse(
            hand_1_mask,
            (int(width * 0.77), int(height * 0.49)),
            (int(width * 0.08), int(height * 0.10)),
            0,
            0,
            360,
            1,
            thickness=-1,
        )

        rgb[tray_mask] = [180, 150, 70]
        rgb[hand_0_mask | hand_1_mask] = [210, 165, 130]
        depth[tray_mask] = self.tray_depth_m
        depth[hand_0_mask | hand_1_mask] = self.hand_depth_m

        segmentation = SegmentationResult(
            instances=(
                SegmentationInstance("hand", hand_0_mask, 1.0, "hand_0"),
                SegmentationInstance("hand", hand_1_mask, 1.0, "hand_1"),
                SegmentationInstance("tray", tray_mask, 1.0, "tray_0"),
            ),
            image_shape=(height, width),
        )
        self.last_masks = SyntheticSceneMasks(segmentation=segmentation)

        return RGBDFrame(
            rgb=rgb,
            depth=depth,
            intrinsics=self.intrinsics,
            timestamp=time.time(),
        )
