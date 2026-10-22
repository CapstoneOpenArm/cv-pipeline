"""Run the complete pipeline on deterministic synthetic RGB-D data."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from cv_pipeline.config import load_config, nested_get
from cv_pipeline.features.simple_features import SimpleGeometricEncoder
from cv_pipeline.pipeline import CVPipeline, save_pipeline_debug
from cv_pipeline.pointcloud.visualization import print_point_cloud_report, visualize_point_clouds
from cv_pipeline.segmentation.synthetic_segmenter import SyntheticColorSegmenter
from cv_pipeline.segmentation.visualization import make_segmentation_overlay
from cv_pipeline.sources.synthetic_rgbd import SyntheticRGBDSource
from cv_pipeline.visualization.depth import colorize_depth, depth_statistics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/default.yaml", help="YAML config path.")
    parser.add_argument("--save-dir", default=None, help="Optional debug output directory.")
    parser.add_argument("--show", action="store_true", help="Show RGB, segmentation, and depth windows.")
    parser.add_argument("--visualize-pointcloud", action="store_true", help="Open Open3D visualization.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    source = SyntheticRGBDSource(
        width=nested_get(config, "rgbd.synthetic.width", 640),
        height=nested_get(config, "rgbd.synthetic.height", 480),
        background_depth_m=nested_get(config, "rgbd.synthetic.background_depth_m", 1.5),
        tray_depth_m=nested_get(config, "rgbd.synthetic.tray_depth_m", 0.9),
        hand_depth_m=nested_get(config, "rgbd.synthetic.hand_depth_m", 0.75),
    )
    pipeline = CVPipeline(
        source=source,
        segmenter=SyntheticColorSegmenter(),
        encoder=SimpleGeometricEncoder(),
        sample_count=nested_get(config, "pointcloud.sample_count", 1024),
        normalize=nested_get(config, "pointcloud.normalize", True),
        depth_min=nested_get(config, "rgbd.depth_min_m", None),
        depth_max=nested_get(config, "rgbd.depth_max_m", None),
    )
    result = pipeline.process_next_frame()

    print("Depth statistics:", depth_statistics(result.depth))
    print_point_cloud_report(result.raw_point_clouds)
    for name, feature in result.features.items():
        print(f"{name} feature shape={feature.shape}, min={feature.min():.4f}, max={feature.max():.4f}")

    if args.save_dir is not None:
        save_pipeline_debug(result, Path(args.save_dir))
    if args.show:
        overlay = make_segmentation_overlay(result.rgb_frame, result.segmentation)
        depth_vis = colorize_depth(result.depth)
        cv2.imshow("synthetic rgb", cv2.cvtColor(result.rgb_frame, cv2.COLOR_RGB2BGR))
        cv2.imshow("synthetic segmentation", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        cv2.imshow("synthetic depth", cv2.cvtColor(depth_vis, cv2.COLOR_RGB2BGR))
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    if args.visualize_pointcloud:
        visualize_point_clouds(result.raw_point_clouds)


if __name__ == "__main__":
    main()
