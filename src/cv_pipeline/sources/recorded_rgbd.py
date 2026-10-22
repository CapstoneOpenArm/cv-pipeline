"""Loader for simple prerecorded RGB-D folders."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from cv_pipeline.data_models import CameraIntrinsics, RGBDFrame
from cv_pipeline.sources.rgbd_base import RGBDSource


class RecordedRGBDSource(RGBDSource):
    """Load RGB PNG/JPG files and matching depth NPY files from disk.

    Depth is converted to meters at the source boundary using
    `metadata.json` key `depth_scale_to_meters`. If absent, depth arrays are
    assumed to already be in meters.
    """

    def __init__(self, root: str | Path, *, loop: bool = False) -> None:
        self.root = Path(root)
        self.loop = loop
        if not self.root.exists():
            raise FileNotFoundError(f"RGB-D dataset folder not found: {self.root}")

        self.rgb_dir = self.root / "rgb"
        self.depth_dir = self.root / "depth"
        self.rgb_paths = sorted(
            path for path in self.rgb_dir.glob("*") if path.suffix.lower() in {".png", ".jpg", ".jpeg"}
        )
        self.depth_paths = sorted(self.depth_dir.glob("*.npy"))
        if not self.rgb_paths:
            raise ValueError(f"No RGB frames found in {self.rgb_dir}")
        if len(self.rgb_paths) != len(self.depth_paths):
            raise ValueError(
                f"RGB/depth frame counts differ: {len(self.rgb_paths)} RGB, {len(self.depth_paths)} depth"
            )

        self.intrinsics = self._load_intrinsics(self.root / "intrinsics.json")
        self.metadata = self._load_metadata(self.root / "metadata.json")
        self.depth_scale_to_meters = float(self.metadata.get("depth_scale_to_meters", 1.0))
        if self.depth_scale_to_meters <= 0:
            raise ValueError("depth_scale_to_meters must be positive.")
        self._index = 0

    def get_frame(self) -> RGBDFrame:
        """Return the next recorded RGB-D frame."""

        if self._index >= len(self.rgb_paths):
            if not self.loop:
                raise StopIteration("No more recorded RGB-D frames.")
            self._index = 0

        rgb_path = self.rgb_paths[self._index]
        depth_path = self.depth_paths[self._index]
        self._index += 1

        rgb_bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
        if rgb_bgr is None:
            raise ValueError(f"Could not read RGB frame: {rgb_path}")
        rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)

        depth_raw = np.load(depth_path)
        if depth_raw.ndim != 2:
            raise ValueError(f"Depth frame must have shape HxW: {depth_path}")
        depth = depth_raw.astype(np.float32) * self.depth_scale_to_meters

        return RGBDFrame(rgb=rgb, depth=depth, intrinsics=self.intrinsics)

    @staticmethod
    def _load_intrinsics(path: Path) -> CameraIntrinsics:
        if not path.exists():
            raise FileNotFoundError(f"Missing intrinsics file: {path}")
        with path.open("r", encoding="utf-8") as stream:
            data = json.load(stream)
        return CameraIntrinsics(
            fx=float(data["fx"]),
            fy=float(data["fy"]),
            cx=float(data["cx"]),
            cy=float(data["cy"]),
            width=int(data["width"]),
            height=int(data["height"]),
        )

    @staticmethod
    def _load_metadata(path: Path) -> dict[str, object]:
        if not path.exists():
            return {}
        with path.open("r", encoding="utf-8") as stream:
            data = json.load(stream)
        if not isinstance(data, dict):
            raise ValueError("metadata.json must contain a JSON object.")
        return data
