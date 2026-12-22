"""Temporal gating, hold and smoothing of the per-frame homography."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from futbol_eye.config import PitchConfig
from futbol_eye.domain.timing import check_fps, frames_for
from futbol_eye.domain.types import XY_DIMS, FloatArray, HomographyStatus
from futbol_eye.pitch.homography import HomographyFit, project
from futbol_eye.pitch.one_euro import OneEuroFilter

_N_CORNERS = 4
_W_ROW = 2  # row of the homography that gives the projective depth w


@dataclass(frozen=True, eq=False)
class FrameHomography:
    """Homography state of one frame; matrix and polygon are None only when LOST.

    Instances hold ndarrays, so they compare and hash by identity.
    """

    status: HomographyStatus
    matrix: FloatArray | None  # image pixels -> pitch metres
    # (4, 2): the visible ground quad on the pitch, normally the projected image corners.
    camera_polygon_m: FloatArray | None
    rms_error_m: float | None


LOST_HOMOGRAPHY = FrameHomography(HomographyStatus.LOST, None, None, None)


class HomographyTracker:
    """Smooths reliable homographies and holds the last one through short dropouts.

    A reliable fit has its image corners projected to the pitch; the corners are smoothed with a
    One Euro filter and the matrix is rebuilt from them. An unreliable or missing fit keeps the
    last state for `floor(hold_s * fps)` update calls (HELD), then the status is LOST. A scene
    cut clears the filter and the hold so smoothing never blends across it.

    Horizon in the frame: H is defined up to sign, so it is first sign-normalised to give a
    positive projective depth w at the bottom-centre pixel; if w there is not clearly positive
    the fit is unusable. When a corner's w is below `horizon_margin_rel` times the bottom-centre
    w (it would project mirrored or absurdly far), the frame is still RELIABLE but uses the raw,
    unsmoothed matrix and the visible ground quad: the top edge moves down to the first row
    where both top corners clear the margin. The filter is reset, so the next frame does not
    blend with a different anchor. If no such row lies inside the frame, the fit is unusable.
    """

    def __init__(self, cfg: PitchConfig, frame_size: tuple[int, int], fps: float) -> None:
        width, height = frame_size
        if width <= 0 or height <= 0:
            raise ValueError(f"frame_size must be positive (width, height), got {frame_size}")
        check_fps(fps)
        self._cfg = cfg
        self._size = (float(width), float(height))
        self._corners = np.array(
            [[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float64
        )
        self._max_hold_frames = frames_for(cfg.hold_s, fps, mode="floor")
        self._filter = OneEuroFilter(
            cfg.one_euro_min_cutoff, cfg.one_euro_beta, cfg.one_euro_d_cutoff
        )
        self._last: FrameHomography | None = None
        self._frames_held = 0

    def update(self, t: float, fit: HomographyFit | None, scene_cut: bool) -> FrameHomography:
        """Advance one frame at time `t` (s) and return its homography state.

        Call exactly once per frame. The hold counts `update` calls, so it lasts
        `floor(hold_s * fps)` calls. There is no previous frame at frame 0, so the caller passes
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
        width, height = self._size
        margin = self._cfg.horizon_margin_rel
        h = np.asarray(fit.matrix, dtype=np.float64)
        h31, h32, h33 = h[_W_ROW]
        w_bottom = h31 * width / 2.0 + h32 * height + h33
        if w_bottom < 0:
            h, h31, h32, h33, w_bottom = -h, -h31, -h32, -h33, -w_bottom
        w_scale = abs(h31) * width + abs(h32) * height + abs(h33)
        if not w_bottom > margin * w_scale:
            return None  # the bottom of the frame is on (or past) the horizon
        target = margin * w_bottom
        corner_w = self._corners @ np.array([h31, h32]) + h33
        if np.all(corner_w >= target):
            return self._smooth_corners(t, h, fit.rms_error_m)
        return self._ground_quad(h, target, fit.rms_error_m)

    def _ground_quad(self, h: FloatArray, target: float, rms: float) -> FrameHomography | None:
        """Raw fit with the visible ground quad, for a fit whose horizon is in the frame."""
        width, height = self._size
        h31, h32, h33 = h[_W_ROW]
        y_star = 0.0
        for x in (0.0, width):
            if h31 * x + h32 * height + h33 <= target:
                return None  # this side never clears the margin inside the frame: y* >= height
            if h32 > 0:  # w is linear in y: solve w(x, y) = target directly (then y* < height)
                y_star = max(y_star, (target - h31 * x - h33) / h32)
        self._filter.reset()
        quad = np.array(
            [[0.0, y_star], [width, y_star], [width, height], [0.0, height]], dtype=np.float64
        )
        polygon = project(h, quad)
        return FrameHomography(HomographyStatus.RELIABLE, h, polygon, rms)

    def _smooth_corners(self, t: float, h: FloatArray, rms: float) -> FrameHomography | None:
        corners_m = project(h, self._corners)
        probe = self._filter(t, corners_m.reshape(-1)).reshape(_N_CORNERS, XY_DIMS)
        with np.errstate(all="ignore"):
            matrix = np.asarray(
                cv2.getPerspectiveTransform(
                    self._corners.astype(np.float32), probe.astype(np.float32)
                ),
                dtype=np.float64,
            )
        if not np.all(np.isfinite(matrix)):
            return None
        return FrameHomography(HomographyStatus.RELIABLE, matrix, probe, rms)

    def _hold(self) -> FrameHomography:
        if self._last is None or self._frames_held >= self._max_hold_frames:
            self._reset()  # restart smoothing: the next fit must not blend with stale corners
            return LOST_HOMOGRAPHY
        self._frames_held += 1
        return FrameHomography(
            HomographyStatus.HELD,
            self._last.matrix,
            self._last.camera_polygon_m,
            self._last.rms_error_m,
        )
