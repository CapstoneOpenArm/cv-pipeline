"""Run live webcam segmentation with OpenCV display."""

from __future__ import annotations

import argparse
import time

import cv2

from cv_pipeline.config import load_config, nested_get
from cv_pipeline.segmentation.visualization import make_segmentation_overlay
from cv_pipeline.segmentation.yolo_segmenter import YoloSegmenter
from cv_pipeline.sources.webcam_source import WebcamSource


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="OpenCV webcam index.")
    parser.add_argument("--config", default="config/default.yaml", help="YAML config path.")
    parser.add_argument("--model-path", default=None, help="Override YOLO model path.")
    parser.add_argument("--confidence", type=float, default=None, help="Override confidence threshold.")
    parser.add_argument("--image-size", type=int, default=None, help="Override YOLO image size.")
    parser.add_argument("--frame-skip", type=int, default=0, help="Reuse previous result for this many frames.")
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

    last_result = None
    last_latency_ms = 0.0
    frame_index = 0
    with WebcamSource(args.camera) as source:
        while True:
            frame_rgb = source.read()
            should_segment = last_result is None or args.frame_skip <= 0 or frame_index % (args.frame_skip + 1) == 0
            if should_segment:
                start = time.perf_counter()
                last_result = segmenter.segment(frame_rgb)
                last_latency_ms = (time.perf_counter() - start) * 1000.0

            overlay = make_segmentation_overlay(frame_rgb, last_result)
            fps = 1000.0 / last_latency_ms if last_latency_ms > 0 else 0.0
            cv2.putText(
                overlay,
                f"{last_latency_ms:.1f} ms  {fps:.1f} FPS",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
                lineType=cv2.LINE_AA,
            )
            cv2.imshow("webcam segmentation", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            frame_index += 1
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
