import numpy as np

from futbol_eye.pitch.model import NUM_KEYPOINTS
from futbol_eye.pitch.protocols import NullKeypointDetector


def test_null_detector_yields_zero_conf() -> None:
    frame = np.zeros((72, 128, 3), dtype=np.uint8)
    xy, conf = NullKeypointDetector().detect(frame)
    assert xy.shape == (NUM_KEYPOINTS, 2)
    assert conf.shape == (NUM_KEYPOINTS,)
    assert not conf.any()
