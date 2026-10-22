# CV Pipeline

Modular computer-vision experimentation platform for a dual-arm human-robot
handover project. The current goal is to develop and test the RGB, RGB-D,
segmentation, point-cloud, preprocessing, and encoder interfaces before the
RealSense camera and robot integration are available.

## Architecture

```text
RGB
 ↓
Segmentation
 ↓
Masks
 ↓
Depth + Intrinsics
 ↓
3D Projection
 ↓
Point Clouds
 ↓
Preprocessing
 ↓
Encoder
 ↓
Features
```

Major components are replaceable:

- `Segmenter`: `YoloSegmenter`, `SyntheticColorSegmenter`, future custom models
- `RGBDSource`: `SyntheticRGBDSource`, `RecordedRGBDSource`, future `RealSenseSource`
- `PointCloudEncoder`: `SimpleGeometricEncoder`, `PointNet2Encoder`, future encoders

Visualization and saving are separate from processing functions so each stage
can be inspected without turning the pipeline into a black box.

## Installation

Use Python 3.10 or 3.11 on Windows for good PyTorch, OpenCV, Open3D, and
Ultralytics compatibility.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .[dev]
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

## Things I May Need To Change

Edit `config/default.yaml` or pass CLI overrides:

- YOLO/model path: `segmentation.model_path`
- image input: `--image`
- webcam index: `--camera`
- confidence threshold: `segmentation.confidence_threshold`
- YOLO image size: `segmentation.image_size`
- RGB-D dataset folder: `rgbd.recorded_dataset` or `--dataset`
- camera intrinsics: `rgbd.intrinsics`
- depth units: `metadata.json` key `depth_scale_to_meters`
- depth range: `rgbd.depth_min_m`, `rgbd.depth_max_m`
- point sampling count: `pointcloud.sample_count`
- PointNet++ feature dimension: `encoder.pointnet2_feature_dim`
- debug output location: `debug.output_dir` or `--save-dir`

You should normally not need to modify files in `src/cv_pipeline/` just to
change an experiment setting.

## How To Test Each Stage

Still image segmentation:

```powershell
python scripts/run_image_segmentation.py --image sample_data/images/test.jpg
```

Webcam segmentation:

```powershell
python scripts/run_webcam_segmentation.py --camera 0 --frame-skip 2
```

Synthetic depth, projection, point clouds, preprocessing, and geometric encoder:

```powershell
python scripts/run_synthetic_rgbd.py --save-dir outputs/debug/synthetic_check
```

Show synthetic RGB/depth/segmentation windows:

```powershell
python scripts/run_synthetic_rgbd.py --show
```

Visualize saved point clouds:

```powershell
python scripts/visualize_pointcloud.py outputs/debug/synthetic_check/hand_0_raw_points.npy
```

PointNet++ shape test:

```powershell
python scripts/test_pointnet2_encoder.py --batch-size 2 --points 1024 --feature-dim 256
```

Recorded RGB-D pipeline:

```powershell
python scripts/run_recorded_rgbd.py --dataset sample_data/rgbd/example_001 --save-dir outputs/debug/recorded_check
```

Full pytest suite:

```powershell
python -m pytest
```

## Recorded RGB-D Format

Use this intermediate folder format until the exact RealSense recording format
is known:

```text
sample_data/rgbd/example_001/
  rgb/
    000000.png
    000001.png
  depth/
    000000.npy
    000001.npy
  intrinsics.json
  metadata.json
```

`intrinsics.json`:

```json
{"fx": 600.0, "fy": 600.0, "cx": 320.0, "cy": 240.0, "width": 640, "height": 480}
```

`metadata.json`:

```json
{"depth_scale_to_meters": 0.001}
```

Depth is represented internally in meters.

## Debug Outputs

Optional debug saving can produce:

- `rgb.png`
- `segmentation_overlay.png`
- individual `*_mask.png`
- `depth_visualization.png`
- individual `*_depth.png`
- `*_raw_points.npy`
- `*_processed_points.npy`
- `feature_summary.json`

These files are for inspection only. The normal pipeline returns structured
objects and does not require saving.

## Current Limitations

- Generic pretrained YOLO segmentation may not identify arbitrary trays.
- Generic pretrained YOLO segmentation may not provide useful hand masks.
- Separating two hands may require a custom or fine-tuned model.
- Anatomical left/right hand identification is not guaranteed.
- The laptop webcam provides RGB only, not metric depth.
- Synthetic depth validates software architecture and math, not real sensor quality.
- RealSense RGB and depth must eventually be aligned before projection.
- Correct camera intrinsics are required for correct 3D reconstruction.
- Depth scale and units must be known and converted to meters.
- Untrained PointNet++ validates tensor flow, not meaningful robotics features.
- Pretrained PointNet++ weights from unrelated datasets should not be assumed useful.

## Recommended Next Steps

When prerecorded RealSense RGB-D data is available:

1. Convert one short recording to the intermediate `rgb/`, `depth/`, `intrinsics.json`, `metadata.json` format.
2. Verify depth units and alignment using `run_recorded_rgbd.py --save-dir ...`.
3. Inspect per-instance depth images before trusting point clouds.
4. Tune `depth_min_m`, `depth_max_m`, and `pointcloud.sample_count`.

When the physical RealSense camera is available:

1. Implement `RealSenseSource` only inside `src/cv_pipeline/sources/realsense_source.py`.
2. Convert RealSense depth to meters at the source boundary.
3. Ensure RGB/depth alignment before creating `RGBDFrame`.
4. Keep downstream segmentation, projection, preprocessing, and encoders unchanged.
