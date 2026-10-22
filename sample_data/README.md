# Sample Data

Place small local development inputs here. The repository intentionally does not
include large images, RGB-D recordings, model weights, or sensor captures.

Suggested layout:

```text
sample_data/
  images/
    test.jpg
  rgbd/
    example_001/
      rgb/
        000000.png
      depth/
        000000.npy
      intrinsics.json
      metadata.json
```

Depth arrays are stored internally in meters. If your recording is stored in
millimeters or raw sensor units, set `depth_scale_to_meters` in metadata.
