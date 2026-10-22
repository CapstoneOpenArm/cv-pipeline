"""Run the complete pipeline on a prerecorded RGB-D folder."""

from __future__ import annotations

import argparse
from pathlib import Path

from cv_pipeline.config import load_config, nested_get
from cv_pipeline.features.simple_features import SimpleGeometricEncoder
from cv_pipeline.pipeline import CVPipeline, save_pipeline_debug
from cv_pipeline.pointcloud.visualization import print_point_cloud_report
from cv_pipeline.segmentation.yolo_segmenter import YoloSegmenter
from cv_pipeline.sources.recorded_rgbd import RecordedRGBDSource
from cv_pipeline.visualization.depth import depth_statistics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=None, help="Recorded RGB-D dataset folder.")
    parser.add_argument("--config", default="config/default.yaml", help="YAML config path.")
    parser.add_argument("--model-path", default=None, help="Override YOLO model path.")
    parser.add_argument("--save-dir", default=None, help="Optional debug output directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    source = RecordedRGBDSource(args.dataset or nested_get(config, "rgbd.recorded_dataset"))
    segmenter = YoloSegmenter(
        args.model_path or nested_get(config, "segmentation.model_path"),
        device=nested_get(config, "segmentation.device", "cpu"),
        confidence_threshold=nested_get(config, "segmentation.confidence_threshold", 0.25),
        image_size=nested_get(config, "segmentation.image_size", 640),
        class_aliases=nested_get(config, "segmentation.class_aliases", {}),
    )
    pipeline = CVPipeline(
        source=source,
        segmenter=segmenter,
        encoder=SimpleGeometricEncoder(),
        sample_count=nested_get(config, "pointcloud.sample_count", 1024),
        normalize=nested_get(config, "pointcloud.normalize", True),
        depth_min=nested_get(config, "rgbd.depth_min_m", None),
        depth_max=nested_get(config, "rgbd.depth_max_m", None),
    )
    result = pipeline.process_next_frame()
    print("Depth statistics:", depth_statistics(result.depth))
    print_point_cloud_report(result.raw_point_clouds)
    if args.save_dir is not None:
        save_pipeline_debug(result, Path(args.save_dir))


if __name__ == "__main__":
    main()
