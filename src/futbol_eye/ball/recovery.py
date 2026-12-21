"""Ball selection, outlier rejection and gap interpolation.

All time-based limits are given in seconds and converted with the clip's `fps`.
Missing positions are NaN. Gaps are only ever filled between two observed points; leading and
trailing gaps are never extrapolated.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from futbol_eye.config import BallConfig
from futbol_eye.domain.types import Detections, FloatArray, Role

_KMH_PER_MS = 3.6
_XY = 2
_MIN_POINTS_FOR_EDGE_RULE = 3
# Absorbs float error in max_gap_s * fps (for example 1.0 * 29.97).
_FRAME_EPS = 1e-9


@dataclass(frozen=True)
class BallTrack:
    """Per-frame ball position. NaN rows are frames without a ball."""

    image_xy: FloatArray
    pitch_xy: FloatArray
    interpolated: NDArray[np.bool_]

    def __post_init__(self) -> None:
        image = np.array(self.image_xy, dtype=np.float64, copy=True)
        pitch = np.array(self.pitch_xy, dtype=np.float64, copy=True)
        flags = np.array(self.interpolated, dtype=np.bool_, copy=True)
        if image.ndim != _XY or image.shape[1] != _XY:
            raise ValueError(f"image_xy must have shape (T, 2), got {image.shape}")
        if pitch.shape != image.shape:
            raise ValueError(f"pitch_xy must have shape {image.shape}, got {pitch.shape}")
        if flags.shape != (len(image),):
            raise ValueError(f"interpolated must have shape ({len(image)},), got {flags.shape}")
        object.__setattr__(self, "image_xy", image)
        object.__setattr__(self, "pitch_xy", pitch)
        object.__setattr__(self, "interpolated", flags)

    @classmethod
    def missing(cls, n_frames: int) -> BallTrack:
        """A track of `n_frames` frames with no ball anywhere."""
        return cls(
            image_xy=np.full((n_frames, _XY), np.nan),
            pitch_xy=np.full((n_frames, _XY), np.nan),
            interpolated=np.zeros(n_frames, dtype=np.bool_),
        )

    def __len__(self) -> int:
        return len(self.image_xy)


def select_ball(dets: Detections) -> FloatArray | None:
    """Centre (x, y) of the highest-confidence ball box, or None if there is no ball.

    When several ball candidates appear in one frame only the most confident is kept.
    """
    balls = dets.of_roles(Role.BALL)
    if len(balls) == 0:
        return None
    box = balls.xyxy[int(np.argmax(balls.confidence))]
    return np.array([(box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0], dtype=np.float64)


def _bad_pairs(
    track: BallTrack, idx: NDArray[np.intp], fps: float, frame_diag: float, cfg: BallConfig
) -> NDArray[np.bool_]:
    """For each pair of consecutive observed frames, whether the jump is implausible.

    Pitch-space speed is used when both points have a pitch position, otherwise the image-space
    jump is compared with the frame-diagonal fraction, scaled by the frames elapsed.
    """
    frames = np.diff(idx).astype(np.float64)
    image = track.image_xy[idx]
    pitch = track.pitch_xy[idx]
    image_dist = np.linalg.norm(np.diff(image, axis=0), axis=1)
    pitch_dist = np.linalg.norm(np.diff(pitch, axis=0), axis=1)
    has_pitch = np.isfinite(pitch_dist)
    speed_kmh = pitch_dist / (frames / fps) * _KMH_PER_MS
    bad_pitch = speed_kmh > cfg.max_speed_kmh
    bad_image = image_dist > cfg.max_jump_frame_diag_fraction * frame_diag * frames
    return np.where(has_pitch, bad_pitch, bad_image)


def reject_outliers(track: BallTrack, fps: float, frame_diag: float, cfg: BallConfig) -> BallTrack:
    """Set isolated implausible ball positions to NaN.

    A point is an outlier when the jump from the previous observed point and the jump to the
    next one are both implausible (spike). The first and last points use their single neighbour,
    and only when the track has at least three points, because with fewer it is impossible to
    tell which of two inconsistent points is wrong. Runs of several consecutive outliers are not
    detected.
    """
    observed = np.isfinite(track.image_xy).all(axis=1)
    idx = np.flatnonzero(observed)
    if len(idx) < _MIN_POINTS_FOR_EDGE_RULE:
        return replace(track)
    bad = _bad_pairs(track, idx, fps, frame_diag, cfg)
    spike = np.zeros(len(idx), dtype=np.bool_)
    spike[1:-1] = bad[:-1] & bad[1:]
    spike[0] = bad[0] and not spike[1]
    spike[-1] = bad[-1] and not spike[-2]
    drop = idx[spike]
    image = track.image_xy.copy()
    pitch = track.pitch_xy.copy()
    image[drop] = np.nan
    pitch[drop] = np.nan
    return BallTrack(image_xy=image, pitch_xy=pitch, interpolated=track.interpolated)


def interpolate_gaps(track: BallTrack, fps: float, cfg: BallConfig) -> BallTrack:
    """Fill short gaps between two observed points by linear interpolation.

    A gap is filled when its length, in frames, is at most `cfg.max_gap_s * fps`, so a gap of
    exactly `max_gap_s` is filled and a longer one stays NaN. Filled frames are flagged in
    `interpolated`. Pitch positions are filled only when both endpoints have one.
    """
    n = len(track)
    observed = np.isfinite(track.image_xy).all(axis=1)
    idx = np.flatnonzero(observed)
    if len(idx) < _XY:
        return replace(track)
    max_frames = int(np.floor(cfg.max_gap_s * fps + _FRAME_EPS))
    left, right = idx[:-1], idx[1:]
    fillable = (right - left - 1) <= max_frames

    t = np.arange(n)
    k = np.searchsorted(idx, t, side="right") - 1
    inside = (k >= 0) & (k < len(idx) - 1) & ~observed
    kc = np.clip(k, 0, len(idx) - 2)
    fill = inside & fillable[kc]
    frac = ((t - left[kc]) / (right[kc] - left[kc]))[:, None]

    def lerp(values: FloatArray) -> FloatArray:
        a, b = values[left[kc]], values[right[kc]]
        return a + frac * (b - a)

    image = np.where(fill[:, None], lerp(track.image_xy), track.image_xy)
    pitch_ends = np.isfinite(track.pitch_xy[left[kc]]).all(axis=1) & np.isfinite(
        track.pitch_xy[right[kc]]
    ).all(axis=1)
    fill_pitch = (fill & pitch_ends)[:, None]
    pitch = np.where(fill_pitch, lerp(track.pitch_xy), track.pitch_xy)
    return BallTrack(image_xy=image, pitch_xy=pitch, interpolated=track.interpolated | fill)
