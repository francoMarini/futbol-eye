"""Ultralytics YOLO26-pose pitch keypoint adapter. Imports ``ultralytics`` (``ml`` extra)."""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from ultralytics import YOLO

from futbol_eye.domain.types import FloatArray
from futbol_eye.pitch.model import NUM_KEYPOINTS
from futbol_eye.pitch.protocols import KeypointDetector


class UltralyticsKeypointDetector(KeypointDetector):
    def __init__(self, weights: Path, imgsz: int, conf: float) -> None:
        self._model = YOLO(str(weights))
        self._imgsz = imgsz
        self._conf = conf

    def detect(self, frame: NDArray[np.uint8]) -> tuple[FloatArray, FloatArray]:
        xy = np.zeros((NUM_KEYPOINTS, 2))
        conf = np.zeros(NUM_KEYPOINTS)
        result = self._model.predict(frame, imgsz=self._imgsz, conf=self._conf, verbose=False)[0]
        keypoints = result.keypoints
        boxes = result.boxes
        if keypoints is None or boxes is None or len(boxes) == 0 or keypoints.conf is None:
            return xy, conf
        best = int(boxes.conf.cpu().numpy().argmax())
        xy = keypoints.xy.cpu().numpy()[best].astype(np.float64)
        conf = keypoints.conf.cpu().numpy()[best].astype(np.float64)
        conf = np.where(conf >= self._conf, conf, 0.0)
        return xy, conf
