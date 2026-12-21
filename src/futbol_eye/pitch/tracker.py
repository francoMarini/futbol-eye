"""Temporal gating, hold and smoothing of the per-frame homography."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from futbol_eye.config import PitchConfig
from futbol_eye.domain.types import FloatArray, HomographyStatus
from futbol_eye.pitch.homography import HomographyFit, project
from futbol_eye.pitch.one_euro import OneEuroFilter

_N_CORNERS = 4
_FLOAT_SLACK = 1e-9  # guards hold_s * fps against float error at the boundary


@dataclass(frozen=True)
class FrameHomography:
    """Homography state of one frame; matrix and polygon are None only when LOST."""

    status: HomographyStatus
    matrix: FloatArray | None  # image pixels -> pitch metres
    camera_polygon_m: FloatArray | None  # (4, 2): image corners projected on the pitch
    rms_error_m: float | None


_LOST = FrameHomography(HomographyStatus.LOST, None, None, None)


class HomographyTracker:
    """Smooths reliable homographies and holds the last one through short dropouts.

    A reliable fit has its image corners projected to the pitch; the corners are smoothed with a
    One Euro filter and the matrix is rebuilt from them. An unreliable or missing fit keeps the
    last state for `hold_s * fps` frames (HELD), then the status is LOST. A scene cut clears the
    filter and the hold so smoothing never blends across it.
    """

    def __init__(self, cfg: PitchConfig, frame_size: tuple[int, int], fps: float) -> None:
        width, height = frame_size
        if width <= 0 or height <= 0:
            raise ValueError(f"frame_size must be positive (width, height), got {frame_size}")
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"fps must be positive and finite, got {fps}")
        self._cfg = cfg
        self._corners = np.array(
            [[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float64
        )
        self._max_hold_frames = math.floor(cfg.hold_s * fps + _FLOAT_SLACK)
        self._filter = OneEuroFilter(
            cfg.one_euro_min_cutoff, cfg.one_euro_beta, cfg.one_euro_d_cutoff
        )
        self._last: FrameHomography | None = None
        self._frames_held = 0

    def update(self, t: float, fit: HomographyFit | None, scene_cut: bool) -> FrameHomography:
        """Advance one frame at time `t` (s) and return its homography state.

        Call exactly once per frame. The hold counts `update` calls, so it lasts
        `hold_s * fps` calls. There is no previous frame at frame 0, so the caller passes
        `scene_cut=False` there.
        """
        if scene_cut:
            self._reset()
        if fit is not None and fit.is_reliable(self._cfg):
            smoothed = self._smooth(t, fit)
            if smoothed is not None:
                self._last = smoothed
                self._frames_held = 0
                return smoothed
        return self._hold()

    def _reset(self) -> None:
        self._filter.reset()
        self._last = None
        self._frames_held = 0

    def _smooth(self, t: float, fit: HomographyFit) -> FrameHomography | None:
        with np.errstate(all="ignore"):
            corners_m = project(fit.matrix, self._corners)
        if not np.all(np.isfinite(corners_m)):
            return None  # a corner on the horizon: treat the fit as unreliable
        probe = self._filter(t, corners_m.reshape(-1)).reshape(_N_CORNERS, 2)
        with np.errstate(all="ignore"):
            matrix = np.asarray(
                cv2.getPerspectiveTransform(
                    self._corners.astype(np.float32), probe.astype(np.float32)
                ),
                dtype=np.float64,
            )
        if not np.all(np.isfinite(matrix)):
            return None
        return FrameHomography(HomographyStatus.RELIABLE, matrix, probe, fit.rms_error_m)

    def _hold(self) -> FrameHomography:
        if self._last is None or self._frames_held >= self._max_hold_frames:
            self._reset()  # restart smoothing: the next fit must not blend with stale corners
            return _LOST
        self._frames_held += 1
        return FrameHomography(
            HomographyStatus.HELD,
            self._last.matrix,
            self._last.camera_polygon_m,
            self._last.rms_error_m,
        )
