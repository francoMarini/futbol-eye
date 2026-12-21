"""Scene cut detection from HSV histogram correlation."""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

_HIST_BINS = 8  # per HSV channel; coarse on purpose, robust to noise and small motion
_HSV_RANGES = [0, 180, 0, 256, 0, 256]


def _histogram(frame: NDArray[np.uint8]) -> NDArray[np.float32]:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [_HIST_BINS] * 3, _HSV_RANGES)
    return np.asarray(cv2.normalize(hist, hist).flatten(), dtype=np.float32)


def is_scene_cut(prev: NDArray[np.uint8], frame: NDArray[np.uint8], threshold: float) -> bool:
    """True when 1 - correlation of the two frames' HSV histograms exceeds `threshold`.

    There is no previous frame at frame 0: the caller passes `scene_cut=False` there.
    Frames of different sizes are compared on their histograms, which are size independent.
    """
    if prev.dtype != np.uint8 or frame.dtype != np.uint8:
        raise ValueError("frames must be uint8 BGR images")
    correlation = float(cv2.compareHist(_histogram(prev), _histogram(frame), cv2.HISTCMP_CORREL))
    return (1.0 - correlation) > threshold
