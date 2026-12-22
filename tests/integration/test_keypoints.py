from pathlib import Path

import cv2
import pytest

from futbol_eye.config import PitchConfig, Settings
from futbol_eye.pitch.model import NUM_KEYPOINTS

pytestmark = pytest.mark.integration

pytest.importorskip("ultralytics")
pytest.importorskip("huggingface_hub")
from futbol_eye.models.hf_download import hub_download  # noqa: E402
from futbol_eye.pitch.ultralytics_keypoints import UltralyticsKeypointDetector  # noqa: E402

FRAMES = Path(__file__).parents[1] / "fixtures" / "frames"
# A COCO person pose model (17 keypoints), auto-downloaded by Ultralytics.
COCO_POSE_FILE = "yolo26n-pose.pt"
FRAME_NAMES = ["frame_1.jpg", "frame_2.jpg", "frame_3.jpg"]


def test_keypoints_on_fixture_frames() -> None:
    models = Settings().models
    pitch = PitchConfig()
    assert models.pitch_revision is not None
    weights = hub_download(
        models.pitch_repo, models.pitch_file, models.pitch_revision, models.cache_dir
    )
    detector = UltralyticsKeypointDetector(
        weights,
        imgsz=pitch.keypoint_imgsz,
        conf=pitch.keypoint_conf,
        box_conf=pitch.keypoint_box_conf,
    )
    visible = 0
    for name in FRAME_NAMES:
        frame = cv2.imread(str(FRAMES / name))
        assert frame is not None
        xy, conf = detector.detect(frame)
        assert xy.shape == (NUM_KEYPOINTS, 2)
        assert conf.shape == (NUM_KEYPOINTS,)
        visible = max(visible, int((conf > 0).sum()))
    assert visible >= pitch.min_points


def test_rejects_pose_model_with_other_keypoint_count() -> None:
    pitch = PitchConfig()
    with pytest.raises(ValueError, match=f"expected {NUM_KEYPOINTS} keypoints"):
        UltralyticsKeypointDetector(
            Settings().models.cache_dir / COCO_POSE_FILE,
            imgsz=pitch.keypoint_imgsz,
            conf=pitch.keypoint_conf,
            box_conf=pitch.keypoint_box_conf,
        )
