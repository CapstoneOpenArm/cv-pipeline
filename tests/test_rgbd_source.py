import json

import cv2
import numpy as np
import pytest

from cv_pipeline.sources.recorded_rgbd import RecordedRGBDSource
from cv_pipeline.sources.synthetic_rgbd import SyntheticRGBDSource


def test_synthetic_rgbd_source() -> None:
    frame = SyntheticRGBDSource(width=64, height=48).get_frame()
    assert frame.rgb.shape == (48, 64, 3)
    assert frame.depth.shape == (48, 64)
    assert np.all(frame.depth > 0)


def test_recorded_rgbd_source_loads_and_scales(tmp_path) -> None:
    root = tmp_path / "example"
    (root / "rgb").mkdir(parents=True)
    (root / "depth").mkdir()

    rgb = np.zeros((3, 4, 3), dtype=np.uint8)
    cv2.imwrite(str(root / "rgb" / "000000.png"), rgb)
    np.save(root / "depth" / "000000.npy", np.ones((3, 4), dtype=np.uint16) * 1000)
    (root / "intrinsics.json").write_text(
        json.dumps({"fx": 1, "fy": 1, "cx": 0, "cy": 0, "width": 4, "height": 3}),
        encoding="utf-8",
    )
    (root / "metadata.json").write_text(json.dumps({"depth_scale_to_meters": 0.001}), encoding="utf-8")

    frame = RecordedRGBDSource(root).get_frame()

    assert frame.rgb.shape == (3, 4, 3)
    np.testing.assert_allclose(frame.depth, np.ones((3, 4), dtype=np.float32))


def test_recorded_rgbd_validation_catches_frame_count_mismatch(tmp_path) -> None:
    root = tmp_path / "bad"
    (root / "rgb").mkdir(parents=True)
    (root / "depth").mkdir()
    cv2.imwrite(str(root / "rgb" / "000000.png"), np.zeros((3, 4, 3), dtype=np.uint8))
    (root / "intrinsics.json").write_text(
        json.dumps({"fx": 1, "fy": 1, "cx": 0, "cy": 0, "width": 4, "height": 3}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        RecordedRGBDSource(root)
