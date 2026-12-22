"""The majority role of a track, and what its shirt colour says about its role and team."""

from collections import Counter

import pytest

from futbol_eye.config import TeamsConfig
from futbol_eye.domain.types import KitColor, Role
from futbol_eye.teams.roles import find_referees, teams_from_kits, track_roles

CFG = TeamsConfig()
FPS = 25.0
KITS = {0: KitColor.BLUE, 1: KitColor.YELLOW}
P, G, R = Role.PLAYER, Role.GOALKEEPER, Role.REFEREE
TRACK, REFEREE = 1, 2


RED, BLUE, YELLOW = KitColor.RED, KitColor.BLUE, KitColor.YELLOW
BLACK, WHITE = KitColor.BLACK, KitColor.WHITE


def _find(
    colors: list[KitColor],
    votes: dict[Role, int],
    *,
    referee: tuple[list[KitColor], int] | None = None,
    kits: dict[int, KitColor] | None = None,
    fps: float = FPS,
) -> set[int]:
    """Run the rule on one track, with an optional majority referee of (colours, frames)."""
    all_votes = {TRACK: Counter(votes)}
    all_colors = {TRACK: Counter(colors)}
    if referee is not None:
        worn, frames = referee
        all_colors[REFEREE] = Counter(worn)
        all_votes[REFEREE] = Counter({R: frames})
    return find_referees(all_votes, all_colors, KITS if kits is None else kits, fps, CFG)


def test_track_role_is_the_most_frequent_and_ties_go_to_the_first_seen() -> None:
    votes = {1: Counter([G, P, G]), 2: Counter([P, R]), 3: Counter([R, P])}
    assert track_roles(votes) == {1: G, 2: P, 3: R}


def test_odd_kit_and_referee_votes_make_a_referee() -> None:
    assert _find([RED] * 5, {P: 90, R: 10}) == {TRACK}


def test_odd_kit_alone_changes_nothing() -> None:
    assert _find([RED] * 5, {P: 100}) == set()


@pytest.mark.parametrize("kit", [BLUE, YELLOW])
def test_referee_votes_alone_change_nothing(kit: KitColor) -> None:
    assert _find([kit] * 5, {P: 60, R: 40}, referee=([kit] * 5, 100)) == set()


@pytest.mark.parametrize(("referee_frames", "found"), [(5, {TRACK}), (4, set())])
def test_smallest_share_of_referee_frames(referee_frames: int, found: set[int]) -> None:
    votes = {P: 100 - referee_frames, R: referee_frames}
    assert _find([RED] * 5, votes) == found


def test_goalkeeper_frames_count_in_the_share() -> None:
    assert _find([RED] * 5, {P: 60, R: 4, G: 36}) == set()


def test_kit_of_a_majority_referee_makes_a_referee() -> None:
    assert _find([RED] * 5, {P: 100}, referee=([RED] * 5, 100)) == {TRACK}


def test_kit_unlike_the_majority_referee_changes_nothing() -> None:
    assert _find([RED] * 5, {P: 100}, referee=([BLACK] * 5, 100)) == set()


@pytest.mark.parametrize(
    ("frames", "fps", "found"), [(25, 25.0, {TRACK}), (24, 25.0, set()), (25, 50.0, set())]
)
def test_majority_referee_must_be_seen_for_a_second(
    frames: int, fps: float, found: set[int]
) -> None:
    assert _find([RED] * 5, {P: 100}, referee=([RED] * 5, frames), fps=fps) == found


@pytest.mark.parametrize(("player_frames", "found"), [(10, {TRACK}), (9, set())])
def test_every_frame_of_a_majority_referee_counts_for_the_second(
    player_frames: int, found: set[int]
) -> None:
    votes = {TRACK: Counter({P: 100}), REFEREE: Counter({R: 15, P: player_frames})}
    colors = {TRACK: Counter([RED]), REFEREE: Counter([RED])}
    assert find_referees(votes, colors, KITS, FPS, CFG) == found


def test_recovered_referee_does_not_recover_others() -> None:
    votes = {1: Counter({P: 90, R: 10}), 2: Counter({P: 100})}
    assert find_referees(votes, {1: Counter([RED]), 2: Counter([RED])}, KITS, FPS, CFG) == {1}


UNUSABLE_KITS = [{0: BLUE, 1: BLUE}, {0: BLUE}, {1: BLUE}, {}]


@pytest.mark.parametrize("kits", UNUSABLE_KITS)
def test_team_kits_that_are_equal_or_unknown_change_nothing(kits: dict[int, KitColor]) -> None:
    assert _find([RED] * 5, {P: 60, R: 40}, referee=([RED] * 5, 100), kits=kits) == set()


def test_goalkeeper_in_an_odd_kit_stays_a_goalkeeper() -> None:
    assert _find([RED] * 5, {G: 60, R: 40}, referee=([RED] * 5, 100)) == set()


@pytest.mark.parametrize(
    ("colors", "found"),
    [
        ([RED, RED, BLUE, WHITE], {TRACK}),  # exactly half
        ([RED, RED, BLUE, WHITE, BLACK], set()),  # most voted, but less than half
        ([], set()),
    ],
)
def test_odd_kit_needs_half_of_the_colours(colors: list[KitColor], found: set[int]) -> None:
    assert _find(colors, {P: 60, R: 40}) == found


@pytest.mark.parametrize("other", [BLUE, WHITE])
def test_tied_kit_colours_change_nothing(other: KitColor) -> None:
    for colors in ([RED, other], [other, RED]):
        assert _find(colors, {P: 60, R: 40}) == set()


def test_majority_referee_with_tied_kit_colours_is_no_reference() -> None:
    assert _find([RED] * 5, {P: 100}, referee=([RED, BLACK], 100)) == set()


def test_track_without_colours_changes_nothing() -> None:
    assert find_referees({1: Counter({P: 60, R: 40})}, {}, KITS, FPS, CFG) == set()


def test_clip_without_any_referee_changes_nothing() -> None:
    votes = {1: Counter({P: 100}), 2: Counter({P: 100}), 3: Counter({G: 100})}
    colors = {1: Counter([BLUE]), 2: Counter([RED])}
    assert find_referees(votes, colors, KITS, FPS, CFG) == set()


@pytest.mark.parametrize(
    ("colors", "team"),
    [
        ({BLUE: 9, YELLOW: 1}, 0),
        ({BLUE: 2, YELLOW: 1, WHITE: 1}, 0),  # exactly half
        ({BLUE: 49, YELLOW: 26, WHITE: 25}, 1),  # most voted, but less than half
        ({BLUE: 5, YELLOW: 5}, 1),  # two people in one track
        ({BLUE: 5, WHITE: 5}, 1),
        ({WHITE: 10}, 1),  # neither team's kit
        ({YELLOW: 10}, 1),
        ({}, 1),
    ],
)
def test_clear_shirt_colour_decides_the_team(colors: dict[KitColor, int], team: int) -> None:
    clustered = {TRACK: 1, 7: 0}
    assert teams_from_kits(clustered, {TRACK: Counter(colors)}, KITS, CFG) == {TRACK: team, 7: 0}
    assert clustered == {TRACK: 1, 7: 0}


@pytest.mark.parametrize(("share", "team"), [(0.6, 0), (0.61, 1)])
def test_share_needed_to_decide_the_team_is_configurable(share: float, team: int) -> None:
    cfg = TeamsConfig(team_kit_min_share=share)
    colors = {TRACK: Counter({BLUE: 6, WHITE: 4})}
    assert teams_from_kits({TRACK: 1}, colors, KITS, cfg) == {TRACK: team}


def test_shirt_colour_gives_no_team_to_a_track_that_was_not_clustered() -> None:
    assert teams_from_kits({}, {TRACK: Counter([BLUE])}, KITS, CFG) == {}


@pytest.mark.parametrize("kits", UNUSABLE_KITS)
def test_team_kits_that_are_equal_or_unknown_move_no_track(kits: dict[int, KitColor]) -> None:
    clustered = {1: 0, 2: 1}
    colors = {1: Counter([BLUE]), 2: Counter([BLUE])}
    assert teams_from_kits(clustered, colors, kits, CFG) == clustered
