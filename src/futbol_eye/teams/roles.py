"""The role of each track, and referees that the detector mostly reads as players."""

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from futbol_eye.config import TeamsConfig
from futbol_eye.domain.types import KitColor, Role
from futbol_eye.teams.kit_color import crop_kit_color


def track_roles(votes: Mapping[int, Counter[Role]]) -> dict[int, Role]:
    """The most frequent role of each track (ties go to the role seen first)."""
    return {tid: count.most_common(1)[0][0] for tid, count in votes.items()}


def seen_long_enough(votes: Counter[Role], fps: float, cfg: TeamsConfig) -> bool:
    """Whether a referee track lasts long enough for its kit to count as the referees' kit."""
    return votes.total() / fps >= cfg.referee_min_seen_s


def _main_kit(
    crops: Iterable[NDArray[np.uint8]], cfg: TeamsConfig
) -> tuple[KitColor, float] | None:
    """The most voted kit colour and its share of the usable crops; None on a tie or no crop."""
    count = Counter(kit for kit in (crop_kit_color(c, cfg) for c in crops) if kit is not None)
    if not count:
        return None
    kit, votes = count.most_common(1)[0]
    if list(count.values()).count(votes) > 1:
        return None
    return kit, votes / count.total()


def find_referees(
    votes: Mapping[int, Counter[Role]],
    crops_by_track: Mapping[int, Sequence[NDArray[np.uint8]]],
    team_kits: Mapping[int, KitColor],
    fps: float,
    cfg: TeamsConfig,
) -> set[int]:
    """Tracks that are players by majority but most likely show a referee.

    `votes` counts the frames of each track by role. Such a track wears neither team's kit
    colour, in at least `referee_kit_min_share` of its usable (not empty) crops, and either was
    read as a referee in at least `referee_min_vote_share` of its frames, or wears the kit colour
    of a track that is a referee by majority and was seen for `referee_min_seen_s`.

    Empty when a team's kit colour is unknown or teams share one: no shirt is then known to be
    odd. A heuristic: a goalkeeper read as a player, in the referees' colour, is taken for one.
    """
    kits = set(team_kits.values())
    if len(kits) < cfg.n_teams:
        return set()
    roles = track_roles(votes)
    main = {tid: _main_kit(crops_by_track.get(tid, ()), cfg) for tid in votes}
    referee_kits = {
        kit[0]
        for tid, kit in main.items()
        if kit is not None and roles[tid] is Role.REFEREE and seen_long_enough(votes[tid], fps, cfg)
    }
    found: set[int] = set()
    for tid, kit in main.items():
        if roles[tid] is not Role.PLAYER or kit is None:
            continue
        name, share = kit
        if name in kits or share < cfg.referee_kit_min_share:
            continue
        referee_share = votes[tid][Role.REFEREE] / votes[tid].total()
        if referee_share >= cfg.referee_min_vote_share or name in referee_kits:
            found.add(tid)
    return found
