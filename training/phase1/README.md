# Phase 1: OpenArm segmentation data

This folder holds the small, first-pass annotation set and tooling. It does not contain production inference code or model training code.

## Files

- `cvat/images/`: 36 extracted JPEGs, 12 from each RGB recording.
- `manifest.csv`: source recording, original zero-based frame index, FPS, timestamp, and dimensions for every image.
- `classes.txt`: required class order: `tray`, then `human`.
- `tools/extract_frames.py`: repeatable diversity-based extraction.
- `tools/cvat_yolo.py`: CVAT export validation and conversion.

Images are named `<recording>_frame_<index>.jpg`, so provenance remains visible even if the manifest is separated. The untouched videos stay under `sample_data/rgbd/raw/`.

## CVAT workflow

1. Create a CVAT project named `OpenArm Phase 1` with labels in this exact order: `tray`, `human`. Use polygon/mask annotation; do not add attributes or extra classes.
2. Create a task under the project and upload all files in `training/phase1/cvat/images/` (zip that folder's contents if the web uploader is easier). This is an images task, not a video task. A task per source recording is also fine; retain the same project labels.
3. Annotate one polygon per visible tray instance. For `human`, annotate each visible hand/forearm as its own instance when distinguishable. There is no left/right identity. Trace visible boundaries; do not complete hidden anatomy through occlusion or beyond the image. If only a hand is visible, label that hand. Avoid including sleeves/table/background in human masks.
4. Save annotations and export the task in **Ultralytics YOLO Segmentation 1.1** format. Download and unzip the export.
5. Validate and convert (from repository root):

   ```powershell
   python training/phase1/tools/cvat_yolo.py path/to/unzipped-cvat-export --validate-only
   python training/phase1/tools/cvat_yolo.py path/to/unzipped-cvat-export --output training/phase1/annotated
   ```

   Conversion copies images and YOLO polygon labels to `images/` and `labels/`, preserves the original manifest, and writes `classes.txt` and a starter `dataset.yaml`. The YAML is deliberately a placeholder; replace its train/val paths with the recording-level split before training. Keep the original CVAT export as the reviewable source of truth.

## Sampling and splitting

The checked-in selection uses 12 frames per recording. The selector spans each full timeline, starts with a middle candidate, then greedily favors appearance changes with at least 15 source frames between picks. Inspect the images and manifest before annotation; rerun into a fresh output folder if changing the selection:

```powershell
python training/phase1/tools/extract_frames.py --frames-per-recording 12 --min-frame-distance 15
```

Do not randomly split these frames. To prevent temporal leakage, assign whole recordings to partitions. With only three recordings, a workable *provisional* split is:

- train: `TrayTwoHandHold` (12)
- validation: `TrayHoldInOut` (12)
- test: `TrayOneHandHold` (12)

This is a very small and confounded evaluation: each split represents one distinct scene/action recording, so performance cannot be separated from recording-specific appearance. Rotating the held-out recording across three runs is more informative, but still not a substitute for multiple independent sessions, people, lighting, and camera setups. Prefer collecting more recordings before claiming generalization; until then treat metrics as exploratory. For any final test, keep that entire recording untouched during model selection.

## Model compatibility and Colab handoff

`src/cv_pipeline/segmentation/yolo_segmenter.py` loads Ultralytics segmentation checkpoints through `YOLO(model_path)` and returns masks by class name; it is compatible with an Ultralytics segmentation checkpoint trained with these names. Keep inference changes in that adapter only if needed. It does not depend on training scripts or CVAT structures.

Recommended starting checkpoint: `yolo11n-seg.pt`, the lightweight YOLO11 nano segmentation model, fine-tuned from its pretrained weights in Colab. It is a practical small baseline; confirm the selected Ultralytics version supports that checkpoint before training. Start with its pretrained COCO weights and dataset YAML. Fine-tuning can adapt features, but a generic checkpoint is not expected to know the custom tray/human classes without annotation and training. The existing `yolov8n-seg.pt` is also a valid compatibility baseline if YOLO11 is not supported in the Colab environment.

After conversion, upload `training/phase1/annotated/` to Drive or Colab, fix the split YAML, and train with Ultralytics segmentation `model.train(data="dataset.yaml", task="segment", ...)`. Export the resulting best weights to the project, then set `segmentation.model_path` in `config/default.yaml` (or pass `--model-path` to the existing image/webcam scripts). No model was trained and no dependencies were installed for Phase 1.

## Next action

Please review the extracted frames, then create the CVAT project/task and annotate/export the batch. The converter will stop on malformed polygons, missing labels, or a class-order mismatch.
