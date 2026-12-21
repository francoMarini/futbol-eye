"""Speed and distance of one track from its pitch positions.

Speed is hidden (NaN, never 0) whenever it cannot be trusted: the smoothing window touches an
unreliable, missing or edge-clipped sample, the track is younger than `min_track_age_s`, or the
value exceeds `max_speed_kmh`. Nothing is interpolated across a gap, and nothing spans a scene
cut: a clean segment (consecutive frames, all usable, no cut inside) is the unit of smoothing,
speed and distance. `TrackSeries.scene_cut` marks the first frame of a new shot, because the
homography tracker can report RELIABLE on both sides of a cut and a surviving track id would
otherwise jump inside one "clean" run.

Visibility is deliberately conservative: a speed is shown only where the whole smoothing window
plus one neighbour frame on each side is clean, so about one second (the window) is lost at each
end of a segment at 25 fps. A hidden speed is never reported as 0.

Distance is summed over the same smoothed positions, so homography jitter does not inflate it.
Near segment ends the smoothing window shrinks symmetrically, so no distance is lost there.
A step whose smoothed speed exceeds `max_speed_kmh` is a glitch and is excluded from the sum
(hide, never replace by zero speed: the spec's rule for implausible values).

Edge-touching samples (`touches_edge`) are treated differently on purpose. Speed excludes them:
a box clipped by the frame border has a foot point that slides with the crop, and a central
difference over one second turns that slide into a false speed. Distance includes them: a
player near the border is still on the pitch and moving, the per-step error from clipping is
small and partly cancels over a run, and dropping those samples would cut the run and
undercount the distance far more than the clipping inflates it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from futbol_eye.config import MetricsConfig
from futbol_eye.domain.timing import KMH_PER_MS, check_fps, frames_for
from futbol_eye.domain.types import XY_DIMS, FloatArray, IntArray

# A distance step needs two samples.
_MIN_SAMPLES_FOR_STEP = 2


@dataclass(frozen=True, eq=False)
class TrackSeries:
    """One track over time. `frames` are strictly increasing and may skip frames.

    Instances hold ndarrays, so they compare and hash by identity.

    `pitch_xy` is (T, 2) in metres, NaN where there is no homography. `reliable` is True where
    the frame's homography is reliable. `touches_edge` is True where the box touches the frame
    border, so its foot point is unreliable. `scene_cut` is True on the first sample of a new
    shot; it defaults to no cuts.
    """

    frames: IntArray
    pitch_xy: FloatArray
    reliable: NDArray[np.bool_]
    touches_edge: NDArray[np.bool_]
    scene_cut: NDArray[np.bool_] | None = None

    def __post_init__(self) -> None:
        frames = np.array(self.frames, dtype=np.int64, copy=True)
        xy = np.array(self.pitch_xy, dtype=np.float64, copy=True)
        reliable = np.array(self.reliable, dtype=np.bool_, copy=True)
        edge = np.array(self.touches_edge, dtype=np.bool_, copy=True)
        n = len(frames)
        cut = (
            np.zeros(n, dtype=np.bool_)
            if self.scene_cut is None
            else np.array(self.scene_cut, dtype=np.bool_, copy=True)
        )
        if frames.ndim != 1:
            raise ValueError(f"frames must be 1-D, got shape {frames.shape}")
        if xy.shape != (n, XY_DIMS):
            raise ValueError(f"pitch_xy must have shape ({n}, 2), got {xy.shape}")
        if reliable.shape != (n,) or edge.shape != (n,) or cut.shape != (n,):
            raise ValueError(f"reliable, touches_edge and scene_cut must have shape ({n},)")
        if n > 1 and np.any(np.diff(frames) <= 0):
            raise ValueError("frames must be strictly increasing")
        object.__setattr__(self, "frames", frames)
        object.__setattr__(self, "pitch_xy", xy)
        object.__setattr__(self, "reliable", reliable)
        object.__setattr__(self, "touches_edge", edge)
        object.__setattr__(self, "scene_cut", cut)

    def __len__(self) -> int:
        return len(self.frames)


def _window_frames(window_s: float, fps: float) -> int:
    """Odd number of frames covering `window_s`, at least 1."""
    n = max(1, frames_for(window_s, fps, mode="round"))
    return n if n % 2 == 1 else n + 1


def smooth_positions(
    xy: FloatArray,
    fps: float,
    window_s: float,
    breaks: NDArray[np.bool_] | None = None,
) -> FloatArray:
    """Centred moving average over `window_s`, applied per run of finite samples.

    NaN samples stay NaN and split the input into runs; the average never crosses a NaN. Rows
    where `breaks` is True start a new run, so nothing is averaged across them (scene cuts).
    Near the ends of a run the window shrinks symmetrically, so a constant-velocity track is
    not biased.
    """
    check_fps(fps)
    pts = np.asarray(xy, dtype=np.float64)
    out = np.full(pts.shape, np.nan)
    half = _window_frames(window_s, fps) // 2
    finite = np.isfinite(pts).all(axis=1)
    n = len(pts)
    brk = np.zeros(n, dtype=np.bool_) if breaks is None else np.asarray(breaks, dtype=np.bool_)
    i = 0
    while i < n:
        if not finite[i]:
            i += 1
            continue
        j = i + 1
        while j < n and finite[j] and not brk[j]:
            j += 1
        run = pts[i:j]
        csum = np.vstack([np.zeros((1, pts.shape[1])), np.cumsum(run, axis=0)])
        k = np.arange(j - i)
        h = np.minimum(half, np.minimum(k, (j - i - 1) - k))
        lo, hi = k - h, k + h + 1
        out[i:j] = (csum[hi] - csum[lo]) / (hi - lo)[:, None]
        i = j
    return out


def _dense(
    series: TrackSeries, usable: NDArray[np.bool_]
) -> tuple[FloatArray, NDArray[np.bool_], NDArray[np.bool_]]:
    """Place samples on a contiguous frame grid.

    Returns positions (NaN where absent or unusable), the usable mask and the cut mask.
    """
    first = int(series.frames[0])
    size = int(series.frames[-1]) - first + 1
    idx = series.frames - first
    xy = np.full((size, XY_DIMS), np.nan)
    ok = np.zeros(size, dtype=np.bool_)
    cut = np.zeros(size, dtype=np.bool_)
    ok[idx] = usable
    cut[idx] = series.scene_cut if series.scene_cut is not None else False
    xy[idx[usable]] = series.pitch_xy[usable]
    return xy, ok, cut


def _usable(series: TrackSeries) -> NDArray[np.bool_]:
    return series.reliable & np.isfinite(series.pitch_xy).all(axis=1)


def speeds_kmh(series: TrackSeries, fps: float, cfg: MetricsConfig) -> FloatArray:
    """Speed per sample in km/h, NaN where hidden.

    Positions are smoothed over `cfg.speed_window_s` and differentiated with a central
    difference. A value is shown only when every sample of its window (plus the two difference
    neighbours) is reliable, present, not clipped by the frame edge and on the same side of
    every scene cut.
    """
    check_fps(fps)
    n = len(series)
    result = np.full(n, np.nan)
    if n == 0:
        return result
    usable = _usable(series) & ~series.touches_edge
    xy, ok, cut = _dense(series, usable)
    smoothed = smooth_positions(xy, fps, cfg.speed_window_s, breaks=cut)

    reach = _window_frames(cfg.speed_window_s, fps) // 2 + 1
    size = len(ok)
    pad = np.ones(reach, dtype=int)
    centre = np.arange(size) + reach
    bad = np.concatenate([pad, (~ok).astype(int), pad])
    bad_sum = np.concatenate([[0], np.cumsum(bad)])
    window_bad = bad_sum[centre + reach + 1] - bad_sum[centre - reach]
    # A cut at position p separates p-1 from p, so it lies inside the window of c when
    # c - reach < p <= c + reach.
    cut_pad = np.concatenate(
        [np.zeros(reach, dtype=int), cut.astype(int), np.zeros(reach, dtype=int)]
    )
    cut_sum = np.concatenate([[0], np.cumsum(cut_pad)])
    window_cuts = cut_sum[centre + reach + 1] - cut_sum[centre - reach + 1]
    clean = (window_bad == 0) & (window_cuts == 0)

    dense_speed = np.full(size, np.nan)
    step = np.zeros(size)
    step[1:-1] = np.linalg.norm(smoothed[2:] - smoothed[:-2], axis=1) / (2.0 / fps)
    dense_speed[clean] = step[clean] * KMH_PER_MS

    idx = series.frames - series.frames[0]
    speed: FloatArray = dense_speed[idx]
    min_age_frames = frames_for(cfg.min_track_age_s, fps, mode="ceil")
    speed[idx < min_age_frames] = np.nan
    speed[speed > cfg.max_speed_kmh] = np.nan
    return speed


def measured_distance_m(series: TrackSeries, fps: float, cfg: MetricsConfig) -> float | None:
    """Distance covered in metres, or None when no step could be counted.

    Positions are smoothed within clean segments. Only steps between consecutive frames whose
    two endpoints both have a reliable pitch position count, and no step spans a gap or a scene
    cut. A step implying more than `cfg.max_speed_kmh` on the smoothed positions is a glitch
    guard: it is excluded from the sum, never replaced by a zero-speed step. None means nothing
    was measurable (hide, never zero); 0.0 means steps were counted and the track did not move.
    """
    check_fps(fps)
    if len(series) < _MIN_SAMPLES_FOR_STEP:
        return None
    xy, ok, cut = _dense(series, _usable(series))
    smoothed = smooth_positions(xy, fps, cfg.speed_window_s, breaks=cut)
    both = ok[:-1] & ok[1:] & ~cut[1:]
    length = np.linalg.norm(np.where(both[:, None], smoothed[1:] - smoothed[:-1], 0.0), axis=1)
    counted = both & (length * fps * KMH_PER_MS <= cfg.max_speed_kmh)
    if not counted.any():
        return None
    return float(length[counted].sum())


def distance_m(series: TrackSeries, fps: float, cfg: MetricsConfig) -> float:
    """Distance covered in metres, for display only; 0.0 when nothing was measurable.

    0.0 here mixes "nothing measurable" with "did not move", so it must not feed any summary or
    output document. Callers that store or aggregate a distance use `measured_distance_m`, which
    returns None for "not measurable" (hide, never zero) and 0.0 only for "did not move".
    """
    return measured_distance_m(series, fps, cfg) or 0.0
