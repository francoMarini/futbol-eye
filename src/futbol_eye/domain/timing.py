"""Frame-rate validation shared by every time-based computation."""

from __future__ import annotations

import math


def check_fps(fps: float) -> None:
    """Raise ValueError unless `fps` is a positive, finite number."""
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"fps must be positive and finite, got {fps}")
