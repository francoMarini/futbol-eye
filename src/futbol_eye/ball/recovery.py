"""The per-frame ball track and gap interpolation.

All time-based limits are given in seconds and converted with the clip's `fps`.
Missing positions are NaN. Gaps are only ever filled between two observed points; leading and
trailing gaps are never extrapolated.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from futbol_eye.config import BallConfig
from futbol_eye.domain.timing import check_fps, frames_for
from futbol_eye.domain.types import XY_DIMS, FloatArray

# Interpolation needs an observed point on each side of a gap.
_MIN_POINTS_FOR_GAP = 2


@dataclass(frozen=True, eq=False)
class BallTrack:
    """Per-frame ball position. NaN rows are frames without a ball.

    Instances hold ndarrays, so they compare and hash by identity.
    """

    image_xy: FloatArray
    pitch_xy: FloatArray
    interpolated: NDArray[np.bool_]

    def __post_init__(self) -> None:
        image = np.array(self.image_xy, dtype=np.float64, copy=True)
        pitch = np.array(self.pitch_xy, dtype=np.float64, copy=True)
        flags = np.array(self.interpolated, dtype=np.bool_, copy=True)
        if image.ndim != XY_DIMS or image.shape[1] != XY_DIMS:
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
            image_xy=np.full((n_frames, XY_DIMS), np.nan),
            pitch_xy=np.full((n_frames, XY_DIMS), np.nan),
            interpolated=np.zeros(n_frames, dtype=np.bool_),
        )

    def __len__(self) -> int:
        return len(self.image_xy)


def cut_mask(breaks: NDArray[np.bool_] | None, n: int) -> NDArray[np.bool_]:
    """Validated scene-cut mask; `breaks[i]` True means a cut between frames i-1 and i."""
    if breaks is None:
        return np.zeros(n, dtype=np.bool_)
    brk = np.asarray(breaks, dtype=np.bool_)
    if brk.shape != (n,):
        raise ValueError(f"breaks must have shape ({n},), got {brk.shape}")
    return brk


def interpolate_gaps(
    track: BallTrack, fps: float, cfg: BallConfig, breaks: NDArray[np.bool_] | None = None
) -> BallTrack:
    """Fill short gaps between two observed points by linear interpolation.

    The gap is counted in missing frames. It is filled when that count is at most
    `cfg.max_gap_s * fps`, so a gap of exactly `max_gap_s` is filled and a longer one stays NaN.
    Filled frames are flagged in `interpolated`.
    Pitch positions are filled only when both endpoints have one.

    `breaks[i]` True means a scene cut between frames i-1 and i (the kinematics convention).
    A gap whose span, from the last observed frame before it to the first observed frame after
    it, contains a cut is never filled: the two endpoints belong to different shots. Callers may
    mark any other place where the ball did not move from one point to the next in the same way.
    """
    check_fps(fps)
    n = len(track)
    brk = cut_mask(breaks, n)
    observed = np.isfinite(track.image_xy).all(axis=1)
    idx = np.flatnonzero(observed)
    if len(idx) < _MIN_POINTS_FOR_GAP:
        return replace(track)
    max_frames = frames_for(cfg.max_gap_s, fps, mode="floor")
    left, right = idx[:-1], idx[1:]
    # cuts[i] counts the cuts at frames 0..i, so cuts[right] - cuts[left] counts the cuts
    # strictly after `left` up to and including `right`: exactly those inside the span.
    cuts = np.cumsum(brk)
    fillable = ((right - left - 1) <= max_frames) & (cuts[right] == cuts[left])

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
