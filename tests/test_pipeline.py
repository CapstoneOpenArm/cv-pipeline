from cv_pipeline.features.simple_features import SimpleGeometricEncoder
from cv_pipeline.pipeline import CVPipeline
from cv_pipeline.segmentation.synthetic_segmenter import SyntheticColorSegmenter
from cv_pipeline.sources.synthetic_rgbd import SyntheticRGBDSource


def test_complete_synthetic_pipeline_with_geometric_encoder() -> None:
    pipeline = CVPipeline(
        source=SyntheticRGBDSource(width=64, height=48),
        segmenter=SyntheticColorSegmenter(),
        encoder=SimpleGeometricEncoder(),
        sample_count=32,
        normalize=True,
        depth_min=0.1,
        depth_max=3.0,
    )

    result = pipeline.process_next_frame()

    assert len(result.segmentation.instances) == 3
    assert len(result.raw_point_clouds) == 3
    assert len(result.processed_point_clouds) == 3
    assert set(result.features) == {"hand_0", "hand_1", "tray_0"}
    for cloud in result.processed_point_clouds:
        assert cloud.points_xyz.shape == (32, 3)
    for feature in result.features.values():
        assert feature.shape == (13,)
