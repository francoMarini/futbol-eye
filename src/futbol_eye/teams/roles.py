"""The role of each track, and referees that the detector mostly reads as players."""

from collections import Counter
from collections.abc import Mapping

from futbol_eye.config import TeamsConfig
from futbol_eye.domain.types import KitColor, Role


def track_roles(votes: Mapping[int, Counter[Role]]) -> dict[int, Role]:
    """The most frequent role of each track (ties go to the role seen first)."""
    return {tid: count.most_common(1)[0][0] for tid, count in votes.items()}


def _seen_long_enough(votes: Counter[Role], fps: float, cfg: TeamsConfig) -> bool:
    """Whether a referee track lasts long enough for its kit to count as the referees' kit."""
    return votes.total() / fps >= cfg.referee_min_seen_s


def _main_kit(count: Counter[KitColor]) -> tuple[KitColor, float] | None:
    """The most common kit colour and its share; None on a tie or without a colour."""
    if not count:
        return None
    kit, votes = count.most_common(1)[0]
    if list(count.values()).count(votes) > 1:
        return None
    return kit, votes / count.total()


def find_referees(
    votes: Mapping[int, Counter[Role]],
    colors_by_track: Mapping[int, Counter[KitColor]],
    team_kits: Mapping[int, KitColor],
    fps: float,
    cfg: TeamsConfig,
) -> set[int]:
    """Tracks that are players by majority but most likely show a referee.

    `votes` counts the frames of each track by role, `colors_by_track` its boxes by shirt colour
    (boxes without a colour are left out). The most common colour of such a track is neither
    team's kit and covers at least `referee_kit_min_share` of those boxes. It also was read as a
    referee in at least `referee_min_vote_share` of its frames, or wears the kit colour of a track
    that is a referee by majority and was seen for `referee_min_seen_s`.

    Empty when a team's kit colour is unknown or teams share one: no shirt is then known to be
    odd. A heuristic: a goalkeeper read as a player, in the referees' colour, is taken for one.
    """
    kits = set(team_kits.values())
    if len(kits) < cfg.n_teams:
        return set()
    roles = track_roles(votes)
    main = {tid: _main_kit(colors_by_track.get(tid, Counter())) for tid in votes}
    referee_kits = {
        kit[0]
        for tid, kit in main.items()
        if kit is not None
        and roles[tid] is Role.REFEREE
        and _seen_long_enough(votes[tid], fps, cfg)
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
