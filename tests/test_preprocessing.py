import numpy as np

from cv_pipeline.pointcloud.preprocessing import (
    normalize_points,
    remove_invalid_points,
    sample_fixed_size,
    voxel_downsample,
)


def test_remove_invalid_points() -> None:
    points = np.array([[1, 2, 3], [np.nan, 0, 0], [1, np.inf, 1]], dtype=np.float32)
    cleaned = remove_invalid_points(points)
    assert cleaned.shape == (1, 3)


def test_sample_fixed_size_exact_count() -> None:
    points = np.array([[0, 0, 0], [1, 1, 1]], dtype=np.float32)
    sampled = sample_fixed_size(points, 5, rng=np.random.default_rng(0))
    assert sampled.shape == (5, 3)


def test_normalization_can_be_denormalized() -> None:
    points = np.array([[0, 0, 1], [2, 0, 1]], dtype=np.float32)
    normalized, transform = normalize_points(points)
    recovered = transform.denormalize(normalized)
    np.testing.assert_allclose(recovered, points, atol=1e-6)


def test_voxel_downsample_reduces_nearby_points() -> None:
    points = np.array([[0.01, 0.01, 0.01], [0.02, 0.02, 0.02], [1.0, 1.0, 1.0]], dtype=np.float32)
    downsampled = voxel_downsample(points, voxel_size=0.1)
    assert downsampled.shape[0] == 2
