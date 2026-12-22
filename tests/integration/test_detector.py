from pathlib import Path

import cv2
import pytest

from futbol_eye.domain.types import Role

pytestmark = pytest.mark.integration

pytest.importorskip("ultralytics")
from futbol_eye.detection.ultralytics_detector import UltralyticsDetector  # noqa: E402

FRAMES = Path(__file__).parents[1] / "fixtures" / "frames"
COCO_WEIGHTS = Path("yolo26n.pt")


@pytest.mark.parametrize("name", ["frame_1.jpg", "frame_2.jpg", "frame_3.jpg"])
def test_coco_detector_finds_people_on_fixture_frame(name: str) -> None:
    frame = cv2.imread(str(FRAMES / name))
    assert frame is not None
    detector = UltralyticsDetector(COCO_WEIGHTS, imgsz=1280, conf=0.1, source="coco")
    detections = detector.detect(frame)
    players = detections.of_roles(Role.PLAYER)
    assert len(players) >= 3
    assert set(detections.roles) <= {Role.PLAYER, Role.BALL}
