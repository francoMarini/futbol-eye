"""Frame-rate validation and seconds-to-frames conversion shared by every time-based computation."""

from __future__ import annotations

import math
from typing import Literal

# Kilometres per hour in one metre per second.
KMH_PER_MS = 3.6

# Absorbs float error in seconds * fps (for example 0.1 * 30 = 3.0000000000000004 or
# 1.0 * 29.97), so a product meant to be a whole number of frames rounds as that number.
_FRAME_EPS = 1e-9
_ROUND_HALF = 0.5

RoundingMode = Literal["floor", "ceil", "round"]


def check_fps(fps: float) -> None:
    """Raise ValueError unless `fps` is a positive, finite number."""
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"fps must be positive and finite, got {fps}")


def frames_for(seconds: float, fps: float, *, mode: RoundingMode) -> int:
    """Number of frames in `seconds` at `fps`.

    `floor` counts the whole frames that fit (for a limit that must not be exceeded), `ceil`
    the frames needed to cover the duration (for a minimum), and `round` the nearest whole
    count, halves rounded up. Every mode absorbs the same float error, so an exact product
    such as 0.5 s at 20 fps is 10 frames in all three.
    """
    check_fps(fps)
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError(f"seconds must be non-negative and finite, got {seconds}")
    product = seconds * fps
    if mode == "floor":
        return math.floor(product + _FRAME_EPS)
    if mode == "ceil":
        return math.ceil(product - _FRAME_EPS)
    if mode == "round":
        return math.floor(product + _ROUND_HALF + _FRAME_EPS)
    raise ValueError(f"mode must be 'floor', 'ceil' or 'round', got {mode!r}")
