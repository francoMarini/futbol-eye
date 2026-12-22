"""The role of each track, and what its shirt colour says about its role and its team."""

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


def _teams_by_kit(team_kits: Mapping[int, KitColor], cfg: TeamsConfig) -> dict[KitColor, int]:
    """The team of each kit; empty when a team's kit colour is unknown or teams share one."""
    by_kit = {kit: team for team, kit in team_kits.items()}
    return by_kit if len(by_kit) >= cfg.n_teams else {}


def teams_from_kits(
    teams: Mapping[int, int],
    colors_by_track: Mapping[int, Counter[KitColor]],
    team_kits: Mapping[int, KitColor],
    cfg: TeamsConfig,
) -> dict[int, int]:
    """`teams`, where a track that clearly wears one team's kit belongs to that team.

    `colors_by_track` counts the boxes of each track by shirt colour (boxes without a colour are
    left out). A track moves when its most common colour is a team's kit and covers at least
    `team_kit_min_share` of those boxes; a tie counts as no colour. Every other track keeps its
    team, and all do when a team's kit colour is unknown or teams share one.
    """
    by_kit = _teams_by_kit(team_kits, cfg)
    out = dict(teams)
    for tid in teams:
        kit = _main_kit(colors_by_track.get(tid, Counter()))
        if kit is not None and kit[0] in by_kit and kit[1] >= cfg.team_kit_min_share:
            out[tid] = by_kit[kit[0]]
    return out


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
    kits = _teams_by_kit(team_kits, cfg)
    if not kits:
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
