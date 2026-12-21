"""Detector protocol: the pipeline depends on this, not on a model library."""

from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from futbol_eye.domain.types import Detections


class Detector(Protocol):
    def detect(self, frame: NDArray[np.uint8]) -> Detections:
        """Detect players, goalkeepers, referees and the ball in one BGR frame."""
        ...
