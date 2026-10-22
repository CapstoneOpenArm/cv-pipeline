import numpy as np
import pytest

from cv_pipeline.features.base import PointCloudEncoder
from cv_pipeline.features.simple_features import SimpleGeometricEncoder


def test_geometric_encoder_interface() -> None:
    encoder: PointCloudEncoder = SimpleGeometricEncoder()
    points = np.array([[0, 0, 0], [1, 2, 3], [2, 2, 2]], dtype=np.float32)
    features = encoder.encode(points)
    assert features.shape == (13,)
    assert np.all(np.isfinite(features))


def test_pointnet2_dimensions_and_finite_values() -> None:
    pytest.importorskip("torch")
    from cv_pipeline.features.pointnet2_encoder import PointNet2Encoder

    rng = np.random.default_rng(0)
    points = rng.normal(size=(2, 128, 3)).astype(np.float32)
    encoder = PointNet2Encoder(feature_dim=32, device="cpu")
    features = encoder.encode_batch(points)
    assert features.shape == (2, 32)
    assert not np.isnan(features).any()
    assert not np.isinf(features).any()
