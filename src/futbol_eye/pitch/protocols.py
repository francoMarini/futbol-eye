"""Keypoint detector protocol: the pipeline depends on this, not on a model library."""

from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from futbol_eye.domain.types import FloatArray


class KeypointDetector(Protocol):
    def detect(self, frame: NDArray[np.uint8]) -> tuple[FloatArray, FloatArray]:
        """Return pitch keypoints xy (n, 2) and confidence (n,); missing points have conf 0."""
        ...
