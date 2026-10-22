# Phase 1 preparation report

Prepared 36 diverse RGB frames (12 per recording) for CVAT annotation under `training/phase1/cvat/images/`. `training/phase1/manifest.csv` records the source video, recording, frame index, timestamp, and image dimensions. Frame selection is reproducible with `training/phase1/tools/extract_frames.py`; annotation and export instructions are in `training/phase1/README.md`.

The CVAT project labels must be ordered `tray`, `human`. Annotate tray polygons and separate visible hand/forearm instances when possible. Export as **Ultralytics YOLO Segmentation 1.1**, then run `training/phase1/tools/cvat_yolo.py <unzipped-export> --validate-only` and convert with `--output training/phase1/annotated`. The converted `dataset.yaml` needs a recording-level split before Colab training.

Use whole recordings for partitions to prevent adjacent-frame leakage. A provisional 1-recording-per-split assignment is documented, but with only three recordings the evaluation is exploratory and confounds split with scene/action; collect independent recordings before making generalization claims. The existing `YoloSegmenter` accepts Ultralytics segmentation checkpoints by path. Recommended lightweight initialization is `yolo11n-seg.pt`; the existing `yolov8n-seg.pt` remains a compatible fallback.

**Next action for you:** review the extracted images and manifest, annotate/export them in CVAT, then share the export or run the converter. No model training or dependency installation was performed.
