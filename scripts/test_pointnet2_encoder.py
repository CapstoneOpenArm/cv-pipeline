"""Validate PointNet2Encoder tensor shapes on CPU with synthetic points."""

from __future__ import annotations

import argparse

import numpy as np

from cv_pipeline.features.pointnet2_encoder import PointNet2Encoder, feature_summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--points", type=int, default=1024)
    parser.add_argument("--feature-dim", type=int, default=256)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(7)
    points = rng.normal(size=(args.batch_size, args.points, 3)).astype(np.float32)
    encoder = PointNet2Encoder(feature_dim=args.feature_dim, device="cpu")
    features = encoder.encode_batch(points)
    expected_shape = (args.batch_size, args.feature_dim)
    if features.shape != expected_shape:
        raise RuntimeError(f"Expected {expected_shape}, got {features.shape}")
    if np.isnan(features).any() or np.isinf(features).any():
        raise RuntimeError("PointNet2Encoder produced NaN or Inf features.")
    print("PointNet2Encoder CPU test passed.")
    print(feature_summary(features))


if __name__ == "__main__":
    main()
