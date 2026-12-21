"""Ultralytics YOLO26-pose pitch keypoint adapter. Imports ``ultralytics`` (``ml`` extra)."""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from ultralytics import YOLO

from futbol_eye.domain.types import FloatArray
from futbol_eye.pitch.model import NUM_KEYPOINTS
from futbol_eye.pitch.protocols import KeypointDetector


class UltralyticsKeypointDetector(KeypointDetector):
    """Pitch keypoints of the most confident pose instance in a frame.

    `box_conf` is the instance (box) threshold passed to Ultralytics; `conf` zeroes single
    keypoints below it. They are separate so a low-scoring instance on unfamiliar footage
    still yields its confident keypoints.
    """

    def __init__(self, weights: Path, imgsz: int, conf: float, box_conf: float) -> None:
        self._model = YOLO(str(weights))
        # PoseModel stores the dataset's kpt_shape, [num_keypoints, dims].
        kpt_shape = getattr(self._model.model, "kpt_shape", None)
        if kpt_shape is None or int(kpt_shape[0]) != NUM_KEYPOINTS:
            msg = (
                f"pitch model {weights} has kpt_shape {kpt_shape}, expected "
                f"{NUM_KEYPOINTS} keypoints: is it a pitch keypoint pose model?"
            )
            raise ValueError(msg)
        self._imgsz = imgsz
        self._conf = conf
        self._box_conf = box_conf

    def detect(self, frame: NDArray[np.uint8]) -> tuple[FloatArray, FloatArray]:
        xy = np.zeros((NUM_KEYPOINTS, 2))
        conf = np.zeros(NUM_KEYPOINTS)
        results = self._model.predict(frame, imgsz=self._imgsz, conf=self._box_conf, verbose=False)
        result = results[0]
        keypoints = result.keypoints
        boxes = result.boxes
        if keypoints is None or boxes is None or len(boxes) == 0 or keypoints.conf is None:
            return xy, conf
        best = int(boxes.conf.cpu().numpy().argmax())
        xy = keypoints.xy.cpu().numpy()[best].astype(np.float64)
        conf = keypoints.conf.cpu().numpy()[best].astype(np.float64)
        conf = np.where(conf >= self._conf, conf, 0.0)
        return xy, conf
