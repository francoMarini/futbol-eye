"""End-of-clip summary: per-track visible time, distance and top speed, and possession.

Rows exist only for players and goalkeepers that have a team in `teams`. Referees and the ball
never get a team row. A player or goalkeeper whose team is missing is excluded too, and
reported once at debug level. A track must be visible at least `summary_min_visible_s`
(inclusive) to appear.

`visible_s` is the number of observed frames over fps, not the span from first to last frame.
Hide, don't zero: `distance_m` is None when the track never had a reliable step, and
`max_speed_kmh` is None when no speed was ever shown.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import structlog

from futbol_eye.config import MetricsConfig
from futbol_eye.domain.timing import check_fps
from futbol_eye.domain.types import Role
from futbol_eye.metrics.kinematics import TrackSeries, distance_m, speeds_kmh
from futbol_eye.metrics.possession import possession_shares

_log = structlog.get_logger(__name__)
_TEAM_ROLES = frozenset({Role.PLAYER, Role.GOALKEEPER})
# Absorbs float error when comparing seconds to the minimum visible time.
_EPS = 1e-9


@dataclass(frozen=True)
class TrackStats:
    track_id: int
    team: int
    role: Role
    visible_s: float
    distance_m: float | None
    max_speed_kmh: float | None


@dataclass(frozen=True)
class ClipStats:
    """Rows grouped by team, each group sorted by `visible_s` descending."""

    tracks: tuple[TrackStats, ...]
    possession: dict[int, float]


def _has_reliable_step(series: TrackSeries) -> bool:
    ok = series.reliable & np.isfinite(series.pitch_xy).all(axis=1)
    if len(series) < 2:  # noqa: PLR2004
        return False
    consecutive = np.diff(series.frames) == 1
    cut = series.scene_cut
    no_cut = np.ones(len(series) - 1, dtype=np.bool_) if cut is None else ~cut[1:]
    return bool(np.any(ok[:-1] & ok[1:] & consecutive & no_cut))


def _measure(s: TrackSeries, fps: float, cfg: MetricsConfig) -> tuple[float | None, float | None]:
    """(distance_m, max_speed_kmh), each None when it could not be measured."""
    speeds = speeds_kmh(s, fps, cfg)
    shown = speeds[np.isfinite(speeds)]
    dist = distance_m(s, fps, cfg) if _has_reliable_step(s) else None
    return dist, (float(np.max(shown)) if len(shown) else None)


def build_clip_stats(  # noqa: PLR0913, PLR0917 - signature fixed by the plan
    series: Mapping[int, TrackSeries],
    teams: Mapping[int, int],
    roles: Mapping[int, Role],
    possession: Sequence[int | None],
    fps: float,
    cfg: MetricsConfig,
) -> ClipStats:
    check_fps(fps)
    rows: list[TrackStats] = []
    no_team: list[int] = []
    for track_id, s in series.items():
        role = roles.get(track_id)
        if role not in _TEAM_ROLES:
            continue
        if track_id not in teams:
            no_team.append(track_id)
            continue
        if len(s) / fps + _EPS < cfg.summary_min_visible_s:
            continue
        assert role is not None  # narrowed by _TEAM_ROLES
        dist, top = _measure(s, fps, cfg)
        rows.append(TrackStats(track_id, teams[track_id], role, len(s) / fps, dist, top))
    if no_team:
        _log.debug("summary_tracks_without_team", track_ids=sorted(no_team))
    rows.sort(key=lambda r: (r.team, -r.visible_s, r.track_id))
    return ClipStats(tracks=tuple(rows), possession=possession_shares(possession))
