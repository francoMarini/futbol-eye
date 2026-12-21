"""Speed and distance of one track from its pitch positions.

Speed is hidden (NaN, never 0) whenever it cannot be trusted: the smoothing window touches an
unreliable, missing or edge-clipped sample, the track is younger than `min_track_age_s`, or the
value exceeds `max_speed_kmh`. Nothing is ever interpolated across a gap: a run of consecutive
valid frames is the unit of smoothing, so a gap (or a scene cut, which makes the frames on
either side unreliable) cannot leak into neighbouring values.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from futbol_eye.config import MetricsConfig
from futbol_eye.domain.timing import check_fps
from futbol_eye.domain.types import FloatArray, IntArray

_KMH_PER_MS = 3.6
_XY = 2
# Absorbs float error in seconds * fps (for example 1.0 * 29.97).
_FRAME_EPS = 1e-9


@dataclass(frozen=True)
class TrackSeries:
    """One track over time. `frames` are strictly increasing and may skip frames.

    `pitch_xy` is (T, 2) in metres, NaN where there is no homography. `reliable` is True where
    the frame's homography is reliable. `touches_edge` is True where the box touches the frame
    border, so its foot point is unreliable.
    """

    frames: IntArray
    pitch_xy: FloatArray
    reliable: NDArray[np.bool_]
    touches_edge: NDArray[np.bool_]

    def __post_init__(self) -> None:
        frames = np.array(self.frames, dtype=np.int64, copy=True)
        xy = np.array(self.pitch_xy, dtype=np.float64, copy=True)
        reliable = np.array(self.reliable, dtype=np.bool_, copy=True)
        edge = np.array(self.touches_edge, dtype=np.bool_, copy=True)
        n = len(frames)
        if frames.ndim != 1:
            raise ValueError(f"frames must be 1-D, got shape {frames.shape}")
        if xy.shape != (n, _XY):
            raise ValueError(f"pitch_xy must have shape ({n}, 2), got {xy.shape}")
        if reliable.shape != (n,) or edge.shape != (n,):
            raise ValueError(f"reliable and touches_edge must have shape ({n},)")
        if n > 1 and np.any(np.diff(frames) <= 0):
            raise ValueError("frames must be strictly increasing")
        object.__setattr__(self, "frames", frames)
        object.__setattr__(self, "pitch_xy", xy)
        object.__setattr__(self, "reliable", reliable)
        object.__setattr__(self, "touches_edge", edge)

    def __len__(self) -> int:
        return len(self.frames)


def _window_frames(window_s: float, fps: float) -> int:
    """Odd number of frames covering `window_s`, at least 1."""
    n = max(1, int(np.floor(window_s * fps + 0.5 + _FRAME_EPS)))
    return n if n % 2 == 1 else n + 1


def smooth_positions(xy: FloatArray, fps: float, window_s: float) -> FloatArray:
    """Centred moving average over `window_s`, applied per run of finite samples.

    NaN samples stay NaN and split the input into runs; the average never crosses a NaN. Near
    the ends of a run the window shrinks symmetrically, so a constant-velocity track is not
    biased.
    """
    check_fps(fps)
    pts = np.asarray(xy, dtype=np.float64)
    out = np.full(pts.shape, np.nan)
    half = _window_frames(window_s, fps) // 2
    finite = np.isfinite(pts).all(axis=1)
    n = len(pts)
    i = 0
    while i < n:
        if not finite[i]:
            i += 1
            continue
        j = i
        while j < n and finite[j]:
            j += 1
        run = pts[i:j]
        csum = np.vstack([np.zeros((1, pts.shape[1])), np.cumsum(run, axis=0)])
        k = np.arange(j - i)
        h = np.minimum(half, np.minimum(k, (j - i - 1) - k))
        lo, hi = k - h, k + h + 1
        out[i:j] = (csum[hi] - csum[lo]) / (hi - lo)[:, None]
        i = j
    return out


def _dense(series: TrackSeries, usable: NDArray[np.bool_]) -> tuple[FloatArray, NDArray[np.bool_]]:
    """Place samples on a contiguous frame grid; absent or unusable frames become NaN."""
    first = int(series.frames[0])
    size = int(series.frames[-1]) - first + 1
    idx = series.frames - first
    xy = np.full((size, _XY), np.nan)
    ok = np.zeros(size, dtype=np.bool_)
    ok[idx] = usable
    xy[idx[usable]] = series.pitch_xy[usable]
    return xy, ok


def _usable(series: TrackSeries) -> NDArray[np.bool_]:
    return series.reliable & np.isfinite(series.pitch_xy).all(axis=1)


def speeds_kmh(series: TrackSeries, fps: float, cfg: MetricsConfig) -> FloatArray:
    """Speed per sample in km/h, NaN where hidden.

    Positions are smoothed over `cfg.speed_window_s` and differentiated with a central
    difference. A value is shown only when every sample of its window (plus the two difference
    neighbours) is reliable, present and not clipped by the frame edge.
    """
    check_fps(fps)
    n = len(series)
    result = np.full(n, np.nan)
    if n == 0:
        return result
    usable = _usable(series) & ~series.touches_edge
    xy, ok = _dense(series, usable)
    smoothed = smooth_positions(xy, fps, cfg.speed_window_s)

    reach = _window_frames(cfg.speed_window_s, fps) // 2 + 1
    size = len(ok)
    bad = np.concatenate([np.ones(reach, dtype=int), (~ok).astype(int), np.ones(reach, dtype=int)])
    csum = np.concatenate([[0], np.cumsum(bad)])
    centre = np.arange(size) + reach
    window_bad = csum[centre + reach + 1] - csum[centre - reach]
    clean = window_bad == 0

    dense_speed = np.full(size, np.nan)
    step = np.zeros(size)
    step[1:-1] = np.linalg.norm(smoothed[2:] - smoothed[:-2], axis=1) / (2.0 / fps)
    dense_speed[clean] = step[clean] * _KMH_PER_MS

    idx = series.frames - series.frames[0]
    speed: FloatArray = dense_speed[idx]
    min_age_frames = int(np.ceil(cfg.min_track_age_s * fps - _FRAME_EPS))
    speed[idx < min_age_frames] = np.nan
    speed[speed > cfg.max_speed_kmh] = np.nan
    return speed


def distance_m(series: TrackSeries, fps: float, cfg: MetricsConfig) -> float:
    """Distance covered in metres.

    Only steps between consecutive frames whose two endpoints both have a reliable pitch
    position count. A step implying more than `cfg.max_speed_kmh` is a tracking or homography
    glitch and is skipped. Gaps are never bridged by a straight line.
    """
    check_fps(fps)
    if len(series) < _XY:
        return 0.0
    usable = _usable(series)
    consecutive = np.diff(series.frames) == 1
    both = usable[:-1] & usable[1:] & consecutive
    delta = series.pitch_xy[1:] - series.pitch_xy[:-1]
    length = np.linalg.norm(np.where(both[:, None], delta, 0.0), axis=1)
    plausible = length * fps * _KMH_PER_MS <= cfg.max_speed_kmh
    return float(length[both & plausible].sum())
