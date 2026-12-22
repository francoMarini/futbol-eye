"""Choice of the ball among all detected candidates by the most plausible path.

A bright shoe is often detected as a ball with a higher confidence than the ball itself, so the
most confident box of a frame says little. The ball moves smoothly and shoes come and go, so the
best-scoring path over a whole shot is chosen instead, by dynamic programming.

Scores are in seconds at confidence 1: what a frame adds is multiplied by its duration, so the
result does not depend on the frame rate. Speeds are in frame diagonals per second.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from futbol_eye.ball.recovery import cut_mask
from futbol_eye.config import BallConfig
from futbol_eye.domain.timing import check_fps, frames_for
from futbol_eye.domain.types import XY_DIMS, Detections, FloatArray, Role, as_points

_NO_NODE = -1
# Absorbs float error in distances and times, so a link at exactly the speed limit is allowed.
_SPEED_RTOL = 1e-9


@dataclass(frozen=True, eq=False)
class BallCandidates:
    """Every ball box of one frame: centres (N, 2) in image pixels and confidences (N,).

    Instances hold ndarrays, so they compare and hash by identity.
    """

    xy: FloatArray
    confidence: FloatArray

    def __post_init__(self) -> None:
        xy = as_points(self.xy, "xy").copy()
        confidence = np.array(self.confidence, dtype=np.float64, copy=True)
        if confidence.shape != (len(xy),):
            raise ValueError(f"confidence must have shape ({len(xy)},), got {confidence.shape}")
        object.__setattr__(self, "xy", xy)
        object.__setattr__(self, "confidence", confidence)

    def __len__(self) -> int:
        return len(self.xy)


@dataclass(frozen=True, eq=False)
class BallPath:
    """The chosen ball of each frame.

    `image_xy` (T, 2) is NaN without a ball. `restarts[i]` True means that the path broke and
    started again at the ball of frame i. The start of a shot is not a restart.
    Instances hold ndarrays, so they compare and hash by identity.
    """

    image_xy: FloatArray
    restarts: NDArray[np.bool_]


def ball_candidates(dets: Detections) -> BallCandidates:
    """The centre and confidence of every ball box in `dets`.

    Boxes with a NaN or infinite value are dropped: they would spoil the score of the whole path.
    """
    balls = dets.of_roles(Role.BALL)
    balls = balls.filter(np.isfinite(balls.xyxy).all(axis=1) & np.isfinite(balls.confidence))
    return BallCandidates(
        xy=(balls.xyxy[:, :XY_DIMS] + balls.xyxy[:, XY_DIMS:]) / 2.0, confidence=balls.confidence
    )


def choose_ball_path(
    frames: Sequence[BallCandidates],
    fps: float,
    frame_diag: float,
    cfg: BallConfig,
    breaks: NDArray[np.bool_] | None = None,
) -> BallPath:
    """The best-scoring ball path, with at most one candidate per frame.

    With dt = 1 / fps, a path scores `(confidence - neutral_confidence) * dt` for each candidate
    on it. A link between two consecutive candidates costs `speed_cost * dt` for each unit of
    speed above `free_speed_diag_per_s`, plus `skipped_frame_cost * dt` per frame skipped, and is
    allowed up to `max_link_speed_diag_per_s` and `max_link_s`. The path may also break and start
    again at any later candidate for `restart_cost_s`. Its first chain is free. A path that would
    not score above zero is no path.

    Of two equal scores the path that ends first wins, then the one that restarts, then the
    shortest link, so the result is deterministic.

    `breaks[i]` True means a scene cut between frames i-1 and i. Each shot is solved on its own.
    """
    check_fps(fps)
    if not frame_diag > 0:
        raise ValueError(f"frame_diag must be positive, got {frame_diag}")
    n = len(frames)
    starts = [0, *np.flatnonzero(cut_mask(breaks, n)).tolist(), n]
    image_xy = np.full((n, XY_DIMS), np.nan)
    restarts = np.zeros(n, dtype=np.bool_)
    for start, stop in itertools.pairwise(starts):
        if stop > start:
            shot = _solve_shot(frames[start:stop], fps, frame_diag, cfg)
            image_xy[start:stop], restarts[start:stop] = shot.image_xy, shot.restarts
    return BallPath(image_xy=image_xy, restarts=restarts)


def _solve_shot(
    frames: Sequence[BallCandidates], fps: float, frame_diag: float, cfg: BallConfig
) -> BallPath:
    """`choose_ball_path` for one shot. Nodes are the candidates of all frames, in frame order."""
    dt = 1.0 / fps
    max_speed = cfg.max_link_speed_diag_per_s * (1.0 + _SPEED_RTOL)
    max_frames = frames_for(cfg.max_link_s, fps, mode="floor")
    sizes = [len(f) for f in frames]
    first = np.concatenate([[0], np.cumsum(sizes)])  # frame t owns nodes first[t]:first[t + 1]
    xy = np.concatenate([f.xy for f in frames])
    frame_of = np.repeat(np.arange(len(frames)), sizes)
    gain = (np.concatenate([f.confidence for f in frames]) - cfg.neutral_confidence) * dt

    score = np.zeros(len(xy))  # best score of a path that ends at each node
    previous = np.full(len(xy), _NO_NODE)
    restarted = np.zeros(len(xy), dtype=np.bool_)  # reached from `previous` without a link
    best_score, best_node = 0.0, _NO_NODE  # best path that ends before the current frame
    for t in range(len(frames)):
        start, stop = first[t], first[t + 1]
        if start == stop:
            continue
        reach, came_from = 0.0, _NO_NODE
        if best_score > cfg.restart_cost_s:
            reach, came_from = best_score - cfg.restart_cost_s, best_node
        score[start:stop], previous[start:stop] = reach, came_from
        restarted[start:stop] = came_from != _NO_NODE

        # Linkable nodes, newest first, so that argmax prefers the shortest of equal links.
        linkable = np.arange(first[max(0, t - max_frames)], start)[::-1]
        if len(linkable):
            elapsed = t - frame_of[linkable]
            distance = np.linalg.norm(xy[start:stop, None] - xy[linkable], axis=2)
            speed = distance / frame_diag / (elapsed * dt)
            cost = cfg.speed_cost * np.maximum(0.0, speed - cfg.free_speed_diag_per_s)
            cost += cfg.skipped_frame_cost * (elapsed - 1)
            total = score[linkable] - cost * dt
            total[speed > max_speed] = -np.inf
            choice = total.argmax(axis=1)
            linked = total[np.arange(len(choice)), choice]
            better = linked > reach
            score[start:stop][better] = linked[better]
            previous[start:stop][better] = linkable[choice[better]]
            restarted[start:stop][better] = False

        score[start:stop] += gain[start:stop]
        top = start + int(score[start:stop].argmax())
        if score[top] > best_score:
            best_score, best_node = float(score[top]), top

    image_xy = np.full((len(frames), XY_DIMS), np.nan)
    restarts = np.zeros(len(frames), dtype=np.bool_)
    node = best_node
    while node != _NO_NODE:
        image_xy[frame_of[node]], restarts[frame_of[node]] = xy[node], restarted[node]
        node = int(previous[node])
    return BallPath(image_xy=image_xy, restarts=restarts)
