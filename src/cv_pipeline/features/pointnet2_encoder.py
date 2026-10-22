"""CPU-compatible PointNet++-style encoder.

This module validates the learned-encoder interface and tensor flow. An
untrained network does not produce semantically meaningful robotics features.
Task-specific training or fine-tuning should be added later and compared
against simpler baselines.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from cv_pipeline.features.base import PointCloudEncoder
from cv_pipeline.pointcloud.preprocessing import validate_points


def _index_points(points: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    batch_size = points.shape[0]
    view_shape = list(indices.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(indices.shape)
    repeat_shape[0] = 1
    batch_indices = torch.arange(batch_size, dtype=torch.long, device=points.device).view(view_shape).repeat(repeat_shape)
    return points[batch_indices, indices, :]


def _farthest_point_sample(xyz: torch.Tensor, npoint: int) -> torch.Tensor:
    batch_size, point_count, _ = xyz.shape
    npoint = min(npoint, point_count)
    centroids = torch.zeros(batch_size, npoint, dtype=torch.long, device=xyz.device)
    distance = torch.full((batch_size, point_count), 1e10, device=xyz.device)
    farthest = torch.zeros(batch_size, dtype=torch.long, device=xyz.device)
    batch_indices = torch.arange(batch_size, dtype=torch.long, device=xyz.device)

    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].view(batch_size, 1, 3)
        dist = torch.sum((xyz - centroid) ** 2, dim=-1)
        distance = torch.minimum(distance, dist)
        farthest = torch.max(distance, dim=-1)[1]
    return centroids


def _knn_indices(points: torch.Tensor, centers: torch.Tensor, k: int) -> torch.Tensor:
    k = min(k, points.shape[1])
    distances = torch.cdist(centers, points)
    return torch.topk(distances, k=k, dim=-1, largest=False)[1]


class _SetAbstraction(nn.Module):
    def __init__(self, npoint: int, k: int, input_channels: int, mlp_channels: tuple[int, ...]) -> None:
        super().__init__()
        self.npoint = npoint
        self.k = k
        layers: list[nn.Module] = []
        current_channels = input_channels + 3
        for channels in mlp_channels:
            layers.append(nn.Conv2d(current_channels, channels, kernel_size=1))
            layers.append(nn.BatchNorm2d(channels))
            layers.append(nn.ReLU(inplace=True))
            current_channels = channels
        self.mlp = nn.Sequential(*layers)

    def forward(
        self,
        xyz: torch.Tensor,
        features: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sample_indices = _farthest_point_sample(xyz, self.npoint)
        centers = _index_points(xyz, sample_indices)
        group_indices = _knn_indices(xyz, centers, self.k)
        grouped_xyz = _index_points(xyz, group_indices)
        grouped_xyz_norm = grouped_xyz - centers.unsqueeze(2)

        if features is not None:
            grouped_features = _index_points(features, group_indices)
            local_features = torch.cat([grouped_xyz_norm, grouped_features], dim=-1)
        else:
            local_features = grouped_xyz_norm

        local_features = local_features.permute(0, 3, 1, 2).contiguous()
        encoded = self.mlp(local_features)
        encoded = torch.max(encoded, dim=-1)[0].transpose(1, 2).contiguous()
        return centers, encoded


class _PointNet2Backbone(nn.Module):
    def __init__(self, feature_dim: int = 256) -> None:
        super().__init__()
        self.sa1 = _SetAbstraction(npoint=128, k=32, input_channels=0, mlp_channels=(32, 64))
        self.sa2 = _SetAbstraction(npoint=32, k=32, input_channels=64, mlp_channels=(128, 256))
        self.head = nn.Sequential(
            nn.Linear(256, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, feature_dim),
        )

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        xyz1, features1 = self.sa1(points, None)
        _xyz2, features2 = self.sa2(xyz1, features1)
        global_features = torch.max(features2, dim=1)[0]
        return self.head(global_features)


class PointNet2Encoder(PointCloudEncoder):
    """PointNet++-style encoder with explicit CPU/GPU device handling."""

    def __init__(
        self,
        *,
        feature_dim: int = 256,
        device: str = "cpu",
        weights_path: str | Path | None = None,
    ) -> None:
        self.feature_dim = feature_dim
        self.device = torch.device(device)
        self.model = _PointNet2Backbone(feature_dim=feature_dim).to(self.device)
        if weights_path is not None:
            state = torch.load(weights_path, map_location=self.device)
            self.model.load_state_dict(state)
        self.model.eval()

    def encode(self, points: np.ndarray) -> np.ndarray:
        """Encode one Nx3 point cloud into a 1D feature vector."""

        validate_points(points)
        batch = points.astype(np.float32, copy=False)[None, :, :]
        return self.encode_batch(batch)[0]

    def encode_batch(self, points: np.ndarray) -> np.ndarray:
        """Encode batched points with shape BxNx3 into BxD features."""

        if points.ndim != 3 or points.shape[2] != 3:
            raise ValueError(f"Expected points with shape BxNx3, got {points.shape}")
        tensor = torch.as_tensor(points, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            features = self.model(tensor)
        return features.detach().cpu().numpy().astype(np.float32)


def feature_summary(features: np.ndarray) -> dict[str, object]:
    """Summarize learned features for numeric inspection."""

    return {
        "shape": list(features.shape),
        "min": float(np.min(features)),
        "max": float(np.max(features)),
        "mean": float(np.mean(features)),
        "std": float(np.std(features)),
        "has_nan": bool(np.isnan(features).any()),
        "has_inf": bool(np.isinf(features).any()),
    }
