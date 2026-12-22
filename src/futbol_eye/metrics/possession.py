"""Team possession from player-ball proximity.

Per frame the nearest player within the possession radius owns the ball, and that player's
team is in possession. The mode is chosen per frame:

- Pitch mode, when the ball has a usable pitch position and at least one player has a usable
  pitch position: only this mode decides the frame. Players are compared by metric distance
  against `possession_radius_m`; players without a pitch position are skipped. If nobody is
  within the radius the frame is "nobody near" and the sticky last team applies, even when
  the image positions would be close: a reliable pitch answer is never overridden by pixels.
- Pixel mode, only when the ball has no usable pitch position or no player has a usable pitch
  position: the image distance to each player is compared against that player's own
  `possession_radius_box_heights * box_height_px`.
- If the ball has neither position, nobody is near.

A ball exactly at the radius counts as near. Ties on distance are broken by the lowest
`track_id`, so the result does not depend on the order of `players`.

Possession is sticky: when nobody is near, the last team keeps it, and it is None only until
some team has had possession. It also survives scene cuts, because the ball keeps its owner
when the camera changes. A non-finite position is treated as missing.

The owner itself is not sticky: `PossessionTracker.owner_id` is None in every frame where nobody
is near, such as during a pass, while the team stays.

Caller contract: pass only players that have a team assignment, never referees.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from futbol_eye.config import MetricsConfig
from futbol_eye.domain.types import XY_DIMS, FloatArray


def _checked_xy(value: FloatArray, name: str) -> FloatArray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (XY_DIMS,):
        raise ValueError(f"{name} must have shape (2,), got {arr.shape}")
    return arr


def _finite_or_none(xy: FloatArray | None, name: str) -> FloatArray | None:
    if xy is None:
        return None
    arr = _checked_xy(xy, name)
    return arr if bool(np.all(np.isfinite(arr))) else None


@dataclass(frozen=True, eq=False)
class PlayerSnapshot:
    """One player in one frame. `pitch_xy` is in metres, `image_xy` and the box height in px.

    `eq=False`: identity equality, because numpy array fields have no meaningful `==`.
    """

    track_id: int
    team: int
    pitch_xy: FloatArray | None
    image_xy: FloatArray
    box_height_px: float

    def __post_init__(self) -> None:
        if not (np.isfinite(self.box_height_px) and self.box_height_px > 0):
            raise ValueError(f"box_height_px must be positive and finite, got {self.box_height_px}")
        if self.pitch_xy is not None:
            _checked_xy(self.pitch_xy, "pitch_xy")
        _checked_xy(self.image_xy, "image_xy")


class PossessionTracker:
    """Stateful per-frame possession with a sticky last team (see the module docstring)."""

    def __init__(self, cfg: MetricsConfig) -> None:
        self._cfg = cfg
        self._team: int | None = None
        self._owner_id: int | None = None

    @property
    def owner_id(self) -> int | None:
        """Track id of the player who has the ball in the last frame fed, None if nobody."""
        return self._owner_id

    def update(
        self,
        ball_pitch: FloatArray | None,
        ball_image: FloatArray | None,
        players: Sequence[PlayerSnapshot],
    ) -> int | None:
        """Feed one frame and return the team in possession (None before the first owner)."""
        ball_p = _finite_or_none(ball_pitch, "ball_pitch")
        ball_i = _finite_or_none(ball_image, "ball_image")
        owner: PlayerSnapshot | None = None
        pitch_cands = (
            [
                (p, xy)
                for p in players
                if (xy := _finite_or_none(p.pitch_xy, "pitch_xy")) is not None
            ]
            if ball_p is not None
            else []
        )
        if ball_p is not None and pitch_cands:
            owner = _best_within(
                (p, float(np.linalg.norm(xy - ball_p)), self._cfg.possession_radius_m)
                for p, xy in pitch_cands
            )
        elif ball_i is not None:
            owner = _best_within(
                (
                    p,
                    float(np.linalg.norm(xy - ball_i)),
                    self._cfg.possession_radius_box_heights * p.box_height_px,
                )
                for p in players
                if (xy := _finite_or_none(p.image_xy, "image_xy")) is not None
            )
        self._owner_id = None if owner is None else owner.track_id
        if owner is not None:
            self._team = owner.team
        return self._team


def _best_within(
    candidates: Iterable[tuple[PlayerSnapshot, float, float]],
) -> PlayerSnapshot | None:
    """Nearest candidate with distance <= its reach; ties go to the lowest track_id."""
    best: tuple[float, int] | None = None
    owner: PlayerSnapshot | None = None
    for p, dist, reach in candidates:
        if dist <= reach and (best is None or (dist, p.track_id) < best):
            best, owner = (dist, p.track_id), p
    return owner


def possession_shares(per_frame: Sequence[int | None]) -> dict[int, float]:
    """Share of frames per team, over frames with possession only; {} when there are none."""
    counts = Counter(t for t in per_frame if t is not None)
    total = sum(counts.values())
    return {team: n / total for team, n in sorted(counts.items())} if total else {}
