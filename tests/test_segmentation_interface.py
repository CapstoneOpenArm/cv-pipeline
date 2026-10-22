import numpy as np

from cv_pipeline.data_models import SegmentationInstance, SegmentationResult
from cv_pipeline.segmentation.base import Segmenter


class MockSegmenter(Segmenter):
    def segment(self, image: np.ndarray) -> SegmentationResult:
        mask = np.zeros(image.shape[:2], dtype=bool)
        mask[0, 0] = True
        return SegmentationResult(
            instances=(SegmentationInstance("hand", mask, 0.9, "hand_0"),),
            image_shape=image.shape[:2],
        )


def test_mock_segmenter_interface() -> None:
    image = np.zeros((4, 5, 3), dtype=np.uint8)
    result = MockSegmenter().segment(image)
    assert result.instances[0].instance_id == "hand_0"
    assert result.instances[0].mask.shape == (4, 5)
