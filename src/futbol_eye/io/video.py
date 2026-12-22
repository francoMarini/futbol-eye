"""Video probing and frame iteration on top of OpenCV."""

from __future__ import annotations

import math
from collections.abc import Iterator
from pathlib import Path
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

from futbol_eye.domain.types import VideoInfo


class InvalidVideoError(ValueError):
    """The file cannot be decoded or reports unusable metadata (fps, frame count, size)."""


def _positive_int(value: float) -> int | None:
    """`value` as an int when it is finite and at least 1, else None."""
    if not math.isfinite(value) or value < 1:
        return None
    return int(value)


def _open(path: Path) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise InvalidVideoError(f"cannot open video: {path}")
    return cap


def probe(path: Path) -> VideoInfo:
    """Read fps, size and frame count; raise `InvalidVideoError` on unusable metadata."""
    cap = _open(path)
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        n_frames = _positive_int(float(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        width = _positive_int(float(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        height = _positive_int(float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    finally:
        cap.release()
    if not math.isfinite(fps) or fps <= 0:
        raise InvalidVideoError(f"invalid frame rate ({fps}) in {path}")
    if n_frames is None:
        raise InvalidVideoError(f"video reports no readable frames: {path}")
    if width is None or height is None:
        raise InvalidVideoError(f"video reports an invalid frame size: {path}")
    return VideoInfo(fps=fps, width=width, height=height, n_frames=n_frames)


def iter_frames(path: Path, target_height: int) -> Iterator[NDArray[np.uint8]]:
    """Yield BGR frames, downscaled to `target_height` rows when taller (never upscaled).

    The aspect ratio is preserved. The capture is released when the iterator is exhausted,
    closed or garbage-collected.
    """
    if target_height < 1:
        raise ValueError(f"target_height must be positive, got {target_height}")
    cap = _open(path)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            height, width = frame.shape[:2]
            if height > target_height:
                new_width = max(1, round(width * target_height / height))
                frame = cv2.resize(frame, (new_width, target_height), interpolation=cv2.INTER_AREA)
            yield cast("NDArray[np.uint8]", frame)
    finally:
        cap.release()
