"""Point-cloud inspection and visualization utilities."""

from __future__ import annotations

from cv_pipeline.data_models import PointCloudInstance
from cv_pipeline.pointcloud.preprocessing import point_cloud_stats


def print_point_cloud_report(point_clouds: tuple[PointCloudInstance, ...]) -> None:
    """Print count, bounds, centroid, and dimensions for each cloud."""

    for cloud in point_clouds:
        stats = point_cloud_stats(cloud.points_xyz)
        print(f"{cloud.instance_id} ({cloud.class_name})")
        print(f"  points: {stats.count}")
        print(f"  centroid: {stats.centroid}")
        print(f"  xyz_min: {stats.xyz_min}")
        print(f"  xyz_max: {stats.xyz_max}")
        print(f"  dimensions: {stats.dimensions}")


def visualize_point_clouds(point_clouds: tuple[PointCloudInstance, ...]) -> None:
    """Visualize one or more point clouds with Open3D."""

    try:
        import open3d as o3d
    except ImportError as exc:
        raise ImportError("Open3D is required for point-cloud visualization.") from exc

    geometries: list[object] = []
    fallback_colors = [
        [0.90, 0.10, 0.20],
        [0.10, 0.70, 0.25],
        [0.10, 0.35, 0.90],
        [0.90, 0.55, 0.10],
    ]
    for index, cloud in enumerate(point_clouds):
        if len(cloud.points_xyz) == 0:
            continue
        geometry = o3d.geometry.PointCloud()
        geometry.points = o3d.utility.Vector3dVector(cloud.points_xyz)
        if cloud.colors_rgb is not None:
            geometry.colors = o3d.utility.Vector3dVector(cloud.colors_rgb)
        else:
            geometry.paint_uniform_color(fallback_colors[index % len(fallback_colors)])
        geometries.append(geometry)

    if not geometries:
        print("No non-empty point clouds to visualize.")
        return
    o3d.visualization.draw_geometries(geometries)
