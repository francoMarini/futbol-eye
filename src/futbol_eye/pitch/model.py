"""FIFA 105 x 68 m pitch model with the 32 Roboflow keypoints."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from futbol_eye.domain.types import FloatArray

# Marking dimensions in metres, from the IFAB Laws of the Game, Law 1
# (The Field of Play) and Law 1 diagrams.
PENALTY_BOX_DEPTH_M = 16.5
PENALTY_BOX_WIDTH_M = 40.32
GOAL_BOX_DEPTH_M = 5.5
GOAL_BOX_WIDTH_M = 18.32
CENTRE_CIRCLE_RADIUS_M = 9.15
PENALTY_SPOT_DISTANCE_M = 11.0

NUM_KEYPOINTS = 32
_HALF = 2.0

# 0-based keypoint indices (the Roboflow `football-field-detection` order).
LEFT_GOAL_LINE_TOP_CORNER = 0
LEFT_PENALTY_BOX_TOP_GOAL_LINE = 1
LEFT_PENALTY_BOX_TOP_CORNER = 9
LEFT_PENALTY_BOX_BOTTOM_CORNER = 12

# Edges between keypoints (0-based), same topology as roboflow/sports.
_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4), (4, 5),
    (6, 7),
    (9, 10), (10, 11), (11, 12),
    (13, 14), (14, 15), (15, 16),
    (17, 18), (18, 19), (19, 20),
    (22, 23),
    (24, 25), (25, 26), (26, 27), (27, 28), (28, 29),
    (0, 13), (1, 9), (2, 6), (3, 7), (4, 12), (5, 16),
    (13, 24), (17, 25), (22, 26), (23, 27), (20, 28), (16, 29),
)  # fmt: skip


@dataclass(frozen=True)
class PitchModel:
    """Pitch in metres: origin top-left, x along the length, y along the width."""

    length_m: float = 105.0
    width_m: float = 68.0

    def keypoints(self) -> FloatArray:
        length, width = self.length_m, self.width_m
        mid_x, mid_y = length / _HALF, width / _HALF
        pb_lo = (width - PENALTY_BOX_WIDTH_M) / _HALF
        pb_hi = (width + PENALTY_BOX_WIDTH_M) / _HALF
        gb_lo = (width - GOAL_BOX_WIDTH_M) / _HALF
        gb_hi = (width + GOAL_BOX_WIDTH_M) / _HALF
        r = CENTRE_CIRCLE_RADIUS_M
        pts = [
            (0, 0), (0, pb_lo), (0, gb_lo), (0, gb_hi), (0, pb_hi), (0, width),
            (GOAL_BOX_DEPTH_M, gb_lo), (GOAL_BOX_DEPTH_M, gb_hi),
            (PENALTY_SPOT_DISTANCE_M, mid_y),
            (PENALTY_BOX_DEPTH_M, pb_lo), (PENALTY_BOX_DEPTH_M, gb_lo),
            (PENALTY_BOX_DEPTH_M, gb_hi), (PENALTY_BOX_DEPTH_M, pb_hi),
            (mid_x, 0), (mid_x, mid_y - r), (mid_x, mid_y + r), (mid_x, width),
            (length - PENALTY_BOX_DEPTH_M, pb_lo), (length - PENALTY_BOX_DEPTH_M, gb_lo),
            (length - PENALTY_BOX_DEPTH_M, gb_hi), (length - PENALTY_BOX_DEPTH_M, pb_hi),
            (length - PENALTY_SPOT_DISTANCE_M, mid_y),
            (length - GOAL_BOX_DEPTH_M, gb_lo), (length - GOAL_BOX_DEPTH_M, gb_hi),
            (length, 0), (length, pb_lo), (length, gb_lo), (length, gb_hi),
            (length, pb_hi), (length, width),
            (mid_x - r, mid_y), (mid_x + r, mid_y),
        ]  # fmt: skip
        return np.asarray(pts, dtype=np.float64)

    def flip_index(self) -> tuple[int, ...]:
        """Index of each keypoint's mirror under ``x -> length - x``."""
        kp = self.keypoints()
        mirrored = kp.copy()
        mirrored[:, 0] = self.length_m - mirrored[:, 0]
        dist = np.linalg.norm(mirrored[:, None, :] - kp[None, :, :], axis=2)
        nearest = dist.argmin(axis=1)
        return tuple(int(i) for i in nearest)

    def lines(self) -> list[tuple[FloatArray, FloatArray]]:
        kp = self.keypoints()
        return [(kp[a], kp[b]) for a, b in _EDGES]

    def contains(self, points: FloatArray, margin_m: float = 0.0) -> NDArray[np.bool_]:
        x, y = points[:, 0], points[:, 1]
        return (
            (x >= -margin_m)
            & (x <= self.length_m + margin_m)
            & (y >= -margin_m)
            & (y <= self.width_m + margin_m)
        )
