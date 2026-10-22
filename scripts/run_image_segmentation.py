"""Run instance segmentation on a still RGB image."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from cv_pipeline.config import load_config, nested_get
from cv_pipeline.segmentation.visualization import save_segmentation_debug, show_segmentation
from cv_pipeline.segmentation.yolo_segmenter import YoloSegmenter
from cv_pipeline.sources.image_source import load_rgb_image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, help="Path to JPG/PNG image.")
    parser.add_argument("--config", default="config/default.yaml", help="YAML config path.")
    parser.add_argument("--model-path", default=None, help="Override YOLO model path.")
    parser.add_argument("--confidence", type=float, default=None, help="Override confidence threshold.")
    parser.add_argument("--image-size", type=int, default=None, help="Override YOLO image size.")
    parser.add_argument("--show-masks", action="store_true", help="Show individual mask windows.")
    parser.add_argument("--save-dir", default=None, help="Optional directory for debug images.")
    parser.add_argument("--no-display", action="store_true", help="Save/print only; do not open windows.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    segmenter = YoloSegmenter(
        args.model_path or nested_get(config, "segmentation.model_path"),
        device=nested_get(config, "segmentation.device", "cpu"),
        confidence_threshold=args.confidence
        if args.confidence is not None
        else nested_get(config, "segmentation.confidence_threshold", 0.25),
        image_size=args.image_size if args.image_size is not None else nested_get(config, "segmentation.image_size", 640),
        class_aliases=nested_get(config, "segmentation.class_aliases", {}),
    )

    image = load_rgb_image(args.image)
    result = segmenter.segment(image)
    print(f"Detected {len(result.instances)} instances:")
    for instance in result.instances:
        print(f"  {instance.instance_id}: {instance.class_name}, confidence={instance.confidence:.3f}")

    if args.save_dir is not None:
        save_segmentation_debug(image, result, Path(args.save_dir))
    if not args.no_display:
        show_segmentation(image, result, show_masks=args.show_masks)
        print("Press any key in an OpenCV window to exit.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
