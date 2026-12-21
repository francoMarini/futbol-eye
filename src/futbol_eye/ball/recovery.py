"""Ball selection, outlier rejection and gap interpolation.

All time-based limits are given in seconds and converted with the clip's `fps`.
Missing positions are NaN. Gaps are only ever filled between two observed points; leading and
trailing gaps are never extrapolated.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from futbol_eye.config import BallConfig
from futbol_eye.domain.timing import KMH_PER_MS, check_fps, frames_for
from futbol_eye.domain.types import XY_DIMS, Detections, FloatArray, Role

_MIN_POINTS_FOR_EDGE_RULE = 3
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


def select_ball(dets: Detections) -> FloatArray | None:
    """Centre (x, y) of the highest-confidence ball box, or None if there is no ball.

    When several ball candidates appear in one frame only the most confident is kept.
    """
    balls = dets.of_roles(Role.BALL)
    if len(balls) == 0:
        return None
    box = balls.xyxy[int(np.argmax(balls.confidence))]
    return np.array([(box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0], dtype=np.float64)


def _cut_mask(breaks: NDArray[np.bool_] | None, n: int) -> NDArray[np.bool_]:
    """Validated scene-cut mask; `breaks[i]` True means a cut between frames i-1 and i."""
    if breaks is None:
        return np.zeros(n, dtype=np.bool_)
    brk = np.asarray(breaks, dtype=np.bool_)
    if brk.shape != (n,):
        raise ValueError(f"breaks must have shape ({n},), got {brk.shape}")
    return brk


def reject_outliers(
    track: BallTrack,
    fps: float,
    frame_diag: float,
    cfg: BallConfig,
    breaks: NDArray[np.bool_] | None = None,
) -> BallTrack:
    """Set implausible ball positions to NaN with a single anchored walk.

    The last accepted sample is the anchor. A sample is accepted when the jump from the anchor
    is plausible for the frames elapsed: pitch-space speed against `max_speed_kmh` when both have
    a pitch position, otherwise the image jump against `max_jump_frame_diag_fraction` times the
    frame diagonal times the elapsed frames. Rejected samples become NaN.

    If rejected samples span more than `max_outlier_run_s`, the ball really moved (or the anchor
    was wrong): the walk re-anchors at the first sample of that run and continues from there.
    A bad first sample is handled by skipping leading samples that disagree with their successor
    and by dropping a leading chain no longer than the run limit when a re-anchor abandons it.
    Tracks with fewer than three observed samples are returned unchanged, since it is impossible
    to tell which of two inconsistent samples is wrong.

    `breaks` marks scene cuts with the kinematics convention: `breaks[i]` True means a cut
    between frames i-1 and i. A cut is a forced re-anchor: the walk restarts after it as if the
    track began there, so a jump across a cut is never rejected. Each shot is walked on its own
    with the rules above (a shot with fewer than three observed samples is kept unchanged).
    """
    check_fps(fps)
    brk = _cut_mask(breaks, len(track))
    idx = np.flatnonzero(np.isfinite(track.image_xy).all(axis=1))
    if len(idx) < _MIN_POINTS_FOR_EDGE_RULE:
        return replace(track)
    max_run = max(1, frames_for(cfg.max_outlier_run_s, fps, mode="floor"))
    shot = np.cumsum(brk)[idx]
    drop: list[NDArray[np.intp]] = []
    for s in np.unique(shot):
        sub = idx[shot == s]
        if len(sub) < _MIN_POINTS_FOR_EDGE_RULE:
            continue
        keep = _anchored_walk(_plausibility(track, sub, fps, frame_diag, cfg), sub, max_run)
        drop.append(sub[~keep])
    dropped = np.concatenate(drop) if drop else np.zeros(0, dtype=np.intp)
    image = track.image_xy.copy()
    pitch = track.pitch_xy.copy()
    image[dropped] = np.nan
    pitch[dropped] = np.nan
    return BallTrack(image_xy=image, pitch_xy=pitch, interpolated=track.interpolated)


def _anchored_walk(
    ok: Callable[[int, int], bool], idx: NDArray[np.intp], max_run: int
) -> NDArray[np.bool_]:
    """Keep mask over the observed samples `idx` of one shot (see `reject_outliers`)."""
    n = len(idx)
    start = 0
    while start < n - 1 and not ok(start, start + 1) and idx[start + 1] - idx[0] <= max_run:
        start += 1
    if start == n - 1 or not ok(start, start + 1):
        start = 0
    keep = np.zeros(n, dtype=np.bool_)
    keep[start] = True
    anchor, chain_first, initial, run_start = start, start, True, -1
    i = start + 1
    while i < n:
        if ok(anchor, i):
            keep[i] = True
            anchor, run_start = i, -1
            i += 1
            continue
        if run_start < 0:
            run_start = i
        if idx[i] - idx[run_start] + 1 > max_run:
            if initial and idx[anchor] - idx[chain_first] + 1 <= max_run:
                keep[chain_first : anchor + 1] = False
            keep[run_start] = True
            anchor, initial, i, run_start = run_start, False, run_start + 1, -1
        else:
            i += 1
    return keep


def _plausibility(
    track: BallTrack, idx: NDArray[np.intp], fps: float, frame_diag: float, cfg: BallConfig
) -> Callable[[int, int], bool]:
    """Return ok(a, b): is the jump between observed samples a < b (positions in idx) plausible."""
    max_speed_ms = cfg.max_speed_kmh / KMH_PER_MS

    def ok(a: int, b: int) -> bool:
        frames = float(idx[b] - idx[a])
        pitch_dist = float(np.linalg.norm(track.pitch_xy[idx[b]] - track.pitch_xy[idx[a]]))
        if np.isfinite(pitch_dist):
            return pitch_dist / (frames / fps) <= max_speed_ms
        image_dist = float(np.linalg.norm(track.image_xy[idx[b]] - track.image_xy[idx[a]]))
        return image_dist <= cfg.max_jump_frame_diag_fraction * frame_diag * frames

    return ok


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
    it, contains a cut is never filled: the two endpoints belong to different shots.
    """
    check_fps(fps)
    n = len(track)
    brk = _cut_mask(breaks, n)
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
