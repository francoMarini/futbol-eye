"""Crop helpers: the torso of a detection, and which frames to crop per track."""

import math
from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from futbol_eye.domain.types import FloatArray

_INSET_LIMIT = 0.5  # the two insets must leave a non-empty crop


def torso_crop(
    frame: NDArray[np.uint8],
    xyxy: FloatArray,
    *,
    inset_fraction: float,
) -> NDArray[np.uint8]:
    """Return the torso of a player box.

    The torso is the upper half of the box. It is trimmed by `inset_fraction` of its own
    width on the left and right and of its own height at the top and bottom, then clipped to
    the frame. The result is a copy, not a view of the frame.
    `inset_fraction` must lie in [0, 0.5). A crop with no area (for example a box
    entirely outside the frame, or a non-finite box) is returned as an empty (0, 0, 3) uint8 array.
    """
    if not 0.0 <= inset_fraction < _INSET_LIMIT:
        msg = f"inset_fraction must be in [0, {_INSET_LIMIT}), got {inset_fraction}"
        raise ValueError(msg)
    x1, y1, x2, y2 = (float(v) for v in xyxy)
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        return np.empty((0, 0, 3), dtype=np.uint8)
    top, bottom = y1, y1 + (y2 - y1) / 2.0
    dx = (x2 - x1) * inset_fraction
    dy = (bottom - top) * inset_fraction
    height, width = frame.shape[:2]
    left = max(0, math.floor(x1 + dx))
    right = min(width, math.ceil(x2 - dx))
    upper = max(0, math.floor(top + dy))
    lower = min(height, math.ceil(bottom - dy))
    if right <= left or lower <= upper:
        return np.empty((0, 0, 3), dtype=np.uint8)
    return frame[upper:lower, left:right].copy()


def sample_crops_per_track(
    track_frames: Mapping[int, Sequence[int]],
    k: int,
    seed: int,
) -> dict[int, list[int]]:
    """Pick up to `k` evenly spaced frames per track.

    A track with at most `k` frames keeps all of them. Otherwise frames are taken at evenly
    spaced positions of the sorted frame list, with no duplicates. The selection is fully
    deterministic; `seed` is accepted for interface stability and does not affect it.
    """
    if k < 1:
        msg = f"k must be >= 1, got {k}"
        raise ValueError(msg)
    out: dict[int, list[int]] = {}
    for track_id, frames in track_frames.items():
        ordered = sorted(set(frames))
        n = len(ordered)
        if n <= k:
            out[track_id] = ordered
        elif k == 1:
            out[track_id] = [ordered[n // 2]]
        else:
            out[track_id] = [ordered[(i * (n - 1)) // (k - 1)] for i in range(k)]
    return out
