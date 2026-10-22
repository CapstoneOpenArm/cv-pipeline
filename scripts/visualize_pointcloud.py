"""Inspect and visualize saved point-cloud NPY files."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from cv_pipeline.data_models import PointCloudInstance
from cv_pipeline.pointcloud.visualization import print_point_cloud_report, visualize_point_clouds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", help="One or more Nx3 .npy point-cloud files.")
    parser.add_argument("--no-window", action="store_true", help="Only print statistics.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    clouds: list[PointCloudInstance] = []
    for path_text in args.paths:
        path = Path(path_text)
        points = np.load(path)
        clouds.append(PointCloudInstance(path.stem, path.stem, points))
    point_clouds = tuple(clouds)
    print_point_cloud_report(point_clouds)
    if not args.no_window:
        visualize_point_clouds(point_clouds)


if __name__ == "__main__":
    main()
