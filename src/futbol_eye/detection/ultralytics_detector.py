"""Ultralytics YOLO26 detector adapter. Imports ``ultralytics`` (``ml`` extra)."""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from ultralytics import YOLO

from futbol_eye.detection.class_map import Source, map_classes
from futbol_eye.detection.protocols import Detector
from futbol_eye.domain.types import Detections


class UltralyticsDetector(Detector):
    def __init__(self, weights: Path, imgsz: int, conf: float, source: Source) -> None:
        self._model = YOLO(str(weights))
        self._imgsz = imgsz
        self._conf = conf
        self._roles = map_classes(self._model.names, source)

    def detect(self, frame: NDArray[np.uint8]) -> Detections:
        result = self._model.predict(frame, imgsz=self._imgsz, conf=self._conf, verbose=False)[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return Detections.empty()
        xyxy = boxes.xyxy.cpu().numpy().astype(np.float64)
        confidence = boxes.conf.cpu().numpy().astype(np.float64)
        class_ids = boxes.cls.cpu().numpy().astype(np.int64)
        keep = np.array([int(c) in self._roles for c in class_ids], dtype=np.bool_)
        return Detections(
            xyxy=xyxy[keep],
            confidence=confidence[keep],
            roles=tuple(self._roles[int(c)] for c in class_ids[keep]),
        )
