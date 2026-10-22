import numpy as np
import pytest

from cv_pipeline.data_models import CameraIntrinsics
from cv_pipeline.pointcloud.projection import masked_depth_to_pointcloud


def test_camera_intrinsics_validation() -> None:
    with pytest.raises(ValueError):
        CameraIntrinsics(fx=0, fy=1, cx=0, cy=0, width=2, height=2)


def test_known_projection_geometry() -> None:
    intrinsics = CameraIntrinsics(fx=2.0, fy=2.0, cx=1.0, cy=1.0, width=3, height=3)
    depth = np.ones((3, 3), dtype=np.float32) * 2.0
    mask = np.zeros((3, 3), dtype=bool)
    mask[1, 1] = True
    mask[1, 2] = True

    points = masked_depth_to_pointcloud(depth, mask, intrinsics)

    np.testing.assert_allclose(points, np.array([[0, 0, 2], [1, 0, 2]], dtype=np.float32))


def test_invalid_depth_handling() -> None:
    intrinsics = CameraIntrinsics(fx=1.0, fy=1.0, cx=0.0, cy=0.0, width=4, height=1)
    depth = np.array([[0.0, np.nan, np.inf, 2.0]], dtype=np.float32)
    mask = np.ones((1, 4), dtype=bool)

    points = masked_depth_to_pointcloud(depth, mask, intrinsics, depth_min=0.1, depth_max=3.0)

    assert points.shape == (1, 3)
    np.testing.assert_allclose(points[0], np.array([6.0, 0.0, 2.0], dtype=np.float32))


def test_mask_depth_dimension_mismatch() -> None:
    intrinsics = CameraIntrinsics(fx=1.0, fy=1.0, cx=0.0, cy=0.0, width=2, height=2)
    with pytest.raises(ValueError):
        masked_depth_to_pointcloud(np.ones((2, 2)), np.ones((3, 3)), intrinsics)
