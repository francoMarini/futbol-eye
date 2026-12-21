"""Core domain types shared across FutbolEye."""

from futbol_eye.domain.timing import check_fps
from futbol_eye.domain.types import (
    XY_DIMS,
    Detections,
    FloatArray,
    HomographyStatus,
    IntArray,
    Role,
    Tracks,
    VideoInfo,
    bottom_center,
)

__all__ = [
    "XY_DIMS",
    "Detections",
    "FloatArray",
    "HomographyStatus",
    "IntArray",
    "Role",
    "Tracks",
    "VideoInfo",
    "bottom_center",
    "check_fps",
]
