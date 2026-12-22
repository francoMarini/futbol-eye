"""Keypoint detector protocol: the pipeline depends on this, not on a model library."""

from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from futbol_eye.domain.types import FloatArray
from futbol_eye.pitch.model import NUM_KEYPOINTS


class KeypointDetector(Protocol):
    def detect(self, frame: NDArray[np.uint8]) -> tuple[FloatArray, FloatArray]:
        """Return pitch keypoints xy (n, 2) and confidence (n,); missing points have conf 0."""
        ...


class NullKeypointDetector(KeypointDetector):
    """Detects nothing: degraded mode and the pre-weights end-to-end run."""

    def detect(self, frame: NDArray[np.uint8]) -> tuple[FloatArray, FloatArray]:
        return np.zeros((NUM_KEYPOINTS, 2)), np.zeros(NUM_KEYPOINTS)
