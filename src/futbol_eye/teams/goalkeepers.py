"""Goalkeeper team assignment."""

from collections.abc import Mapping

import numpy as np

from futbol_eye.domain.types import XY_DIMS, FloatArray


def assign_goalkeepers(
    gk_xy: Mapping[int, FloatArray],
    player_xy: Mapping[int, FloatArray],
    player_team: Mapping[int, int],
) -> dict[int, int]:
    """Give each goalkeeper the team whose player centroid is nearest.

    Centroids are the mean of the `player_xy` of players that have a team in `player_team`.
    All inputs must share one coordinate space (pitch metres or image pixels); the caller
    guarantees this. Ties go to the lowest team id. Goalkeepers are left out of the result
    when no player can be placed.
    """
    by_team: dict[int, list[FloatArray]] = {}
    for track_id, xy in player_xy.items():
        team = player_team.get(track_id)
        if team is not None:
            by_team.setdefault(team, []).append(np.asarray(xy, dtype=np.float64)[:XY_DIMS])
    if not by_team:
        return {}
    centroids = {team: np.mean(pts, axis=0) for team, pts in sorted(by_team.items())}
    out: dict[int, int] = {}
    for gk_id, xy in gk_xy.items():
        point = np.asarray(xy, dtype=np.float64)[:XY_DIMS]
        # min() keeps the first minimum, and the centroids are in ascending team order.
        out[gk_id] = min(centroids, key=lambda t: float(np.linalg.norm(centroids[t] - point)))
    return out
