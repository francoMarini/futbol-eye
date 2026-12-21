import os
from pathlib import Path

import cv2
import pytest

from futbol_eye.config import ModelsConfig, PitchConfig, Settings
from futbol_eye.pitch.model import NUM_KEYPOINTS

pytestmark = pytest.mark.integration

pytest.importorskip("ultralytics")
hf_hub = pytest.importorskip("huggingface_hub")
from futbol_eye.pitch.ultralytics_keypoints import UltralyticsKeypointDetector  # noqa: E402

FRAMES = Path(__file__).parents[1] / "fixtures" / "frames"
# A COCO person pose model (17 keypoints), auto-downloaded by Ultralytics.
COCO_POSE_WEIGHTS = Path("yolo26n-pose.pt")
FRAME_NAMES = ["frame_1.jpg", "frame_2.jpg", "frame_3.jpg"]


@pytest.mark.skipif(
    not os.environ.get("FUTBOL_EYE_MODELS__PITCH_REVISION"),
    reason="FUTBOL_EYE_MODELS__PITCH_REVISION not set: no published pitch weights",
)
def test_keypoints_on_fixture_frames() -> None:
    models: ModelsConfig = Settings().models
    pitch = PitchConfig()
    weights = hf_hub.hf_hub_download(
        repo_id=models.pitch_repo,
        filename=models.pitch_file,
        revision=models.pitch_revision,
    )
    detector = UltralyticsKeypointDetector(
        Path(weights),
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
            COCO_POSE_WEIGHTS,
            imgsz=pitch.keypoint_imgsz,
            conf=pitch.keypoint_conf,
            box_conf=pitch.keypoint_box_conf,
        )
