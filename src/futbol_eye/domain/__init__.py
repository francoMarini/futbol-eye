"""Core domain types shared across FutbolEye."""

from futbol_eye.domain.timing import KMH_PER_MS, RoundingMode, check_fps, frames_for
from futbol_eye.domain.types import (
    XY_DIMS,
    Detections,
    FloatArray,
    HomographyStatus,
    IntArray,
    Role,
    Tracks,
    VideoInfo,
    as_points,
    bottom_center,
)

__all__ = [
    "KMH_PER_MS",
    "XY_DIMS",
    "Detections",
    "FloatArray",
    "HomographyStatus",
    "IntArray",
    "Role",
    "RoundingMode",
    "Tracks",
    "VideoInfo",
    "as_points",
    "bottom_center",
    "check_fps",
    "frames_for",
]
