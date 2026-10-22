"""High-level orchestration for one RGB-D CV pipeline step."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from cv_pipeline.data_models import NormalizationTransform, PipelineResult, PointCloudInstance
from cv_pipeline.features.base import PointCloudEncoder
from cv_pipeline.pointcloud.preprocessing import (
    normalize_points,
    remove_invalid_points,
    sample_fixed_size,
)
from cv_pipeline.pointcloud.projection import segmented_point_clouds
from cv_pipeline.segmentation.base import Segmenter
from cv_pipeline.segmentation.visualization import save_segmentation_debug
from cv_pipeline.sources.rgbd_base import RGBDSource
from cv_pipeline.visualization.depth import colorize_depth, masked_depth


class CVPipeline:
    """Composable RGB-D segmentation, projection, preprocessing, and encoding."""

    def __init__(
        self,
        *,
        source: RGBDSource,
        segmenter: Segmenter,
        encoder: PointCloudEncoder,
        sample_count: int = 1024,
        normalize: bool = True,
        depth_min: float | None = None,
        depth_max: float | None = None,
    ) -> None:
        self.source = source
        self.segmenter = segmenter
        self.encoder = encoder
        self.sample_count = sample_count
        self.normalize = normalize
        self.depth_min = depth_min
        self.depth_max = depth_max

    def process_next_frame(self) -> PipelineResult:
        """Process one frame and return all major intermediate results."""

        frame = self.source.get_frame()
        segmentation = self.segmenter.segment(frame.rgb)
        raw_clouds = segmented_point_clouds(
            frame,
            segmentation,
            depth_min=self.depth_min,
            depth_max=self.depth_max,
        )

        processed_clouds: list[PointCloudInstance] = []
        features: dict[str, np.ndarray] = {}
        transforms: dict[str, NormalizationTransform] = {}

        for cloud in raw_clouds:
            points = remove_invalid_points(cloud.points_xyz)
            points = sample_fixed_size(points, self.sample_count)
            if self.normalize:
                points, transform = normalize_points(points)
                transforms[cloud.instance_id] = transform
            processed = PointCloudInstance(
                class_name=cloud.class_name,
                instance_id=cloud.instance_id,
                points_xyz=points,
                colors_rgb=None,
                side=cloud.side,
            )
            processed_clouds.append(processed)
            features[cloud.instance_id] = self.encoder.encode(points)

        return PipelineResult(
            rgb_frame=frame.rgb,
            depth=frame.depth,
            segmentation=segmentation,
            raw_point_clouds=tuple(raw_clouds),
            processed_point_clouds=tuple(processed_clouds),
            features=features,
            normalization=transforms,
        )


def concatenate_features(features: dict[str, np.ndarray], order: list[str]) -> np.ndarray:
    """Concatenate selected feature vectors only when downstream code requests it."""

    missing = [key for key in order if key not in features]
    if missing:
        raise KeyError(f"Missing feature vectors: {missing}")
    return np.concatenate([features[key] for key in order]).astype(np.float32)


def save_pipeline_debug(result: PipelineResult, output_dir: str | Path) -> None:
    """Save optional human-inspectable outputs for one pipeline result."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    save_segmentation_debug(result.rgb_frame, result.segmentation, output_path)
    depth_vis = colorize_depth(result.depth)
    cv2.imwrite(str(output_path / "depth_visualization.png"), cv2.cvtColor(depth_vis, cv2.COLOR_RGB2BGR))

    for instance in result.segmentation.instances:
        instance_depth = masked_depth(result.depth, instance.mask)
        instance_depth_vis = colorize_depth(instance_depth)
        cv2.imwrite(
            str(output_path / f"{instance.instance_id}_depth.png"),
            cv2.cvtColor(instance_depth_vis, cv2.COLOR_RGB2BGR),
        )

    for cloud in result.raw_point_clouds:
        np.save(output_path / f"{cloud.instance_id}_raw_points.npy", cloud.points_xyz)
    for cloud in result.processed_point_clouds:
        np.save(output_path / f"{cloud.instance_id}_processed_points.npy", cloud.points_xyz)

    summary = {
        key: {
            "shape": list(value.shape),
            "min": float(np.min(value)),
            "max": float(np.max(value)),
            "mean": float(np.mean(value)),
            "std": float(np.std(value)),
            "has_nan": bool(np.isnan(value).any()),
            "has_inf": bool(np.isinf(value).any()),
        }
        for key, value in result.features.items()
    }
    with (output_path / "feature_summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
