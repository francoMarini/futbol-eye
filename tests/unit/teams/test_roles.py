"""The majority role of a track, and the referees that the detector mostly reads as players."""

from collections import Counter

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from futbol_eye.config import TeamsConfig
from futbol_eye.domain.types import KitColor, Role
from futbol_eye.teams.roles import find_referees, track_roles

CFG = TeamsConfig()
FPS = 25.0
KITS = {0: KitColor.BLUE, 1: KitColor.YELLOW}
P, G, R = Role.PLAYER, Role.GOALKEEPER, Role.REFEREE
TRACK, REFEREE = 1, 2


def _crop(h: int, s: int, v: int) -> NDArray[np.uint8]:
    hsv = np.full((8, 6, 3), (h, s, v), dtype=np.uint8)
    return np.asarray(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), dtype=np.uint8)


RED, BLUE, YELLOW = _crop(0, 200, 200), _crop(108, 200, 200), _crop(28, 200, 200)
BLACK, WHITE = _crop(0, 0, 20), _crop(0, 0, 230)
EMPTY = np.empty((0, 0, 3), dtype=np.uint8)


def _find(
    crops: list[NDArray[np.uint8]],
    votes: dict[Role, int],
    *,
    referee: tuple[list[NDArray[np.uint8]], int] | None = None,
    kits: dict[int, KitColor] | None = None,
    fps: float = FPS,
) -> set[int]:
    """Run the rule on one track, with an optional majority referee of (crops, frames)."""
    all_votes = {TRACK: Counter(votes)}
    all_crops = {TRACK: crops}
    if referee is not None:
        all_crops[REFEREE], frames = referee
        all_votes[REFEREE] = Counter({R: frames})
    return find_referees(all_votes, all_crops, KITS if kits is None else kits, fps, CFG)


def test_track_role_is_the_most_frequent_and_ties_go_to_the_first_seen() -> None:
    votes = {1: Counter([G, P, G]), 2: Counter([P, R]), 3: Counter([R, P])}
    assert track_roles(votes) == {1: G, 2: P, 3: R}


def test_odd_kit_and_referee_votes_make_a_referee() -> None:
    assert _find([RED] * 5, {P: 90, R: 10}) == {TRACK}


def test_odd_kit_alone_changes_nothing() -> None:
    assert _find([RED] * 5, {P: 100}) == set()


@pytest.mark.parametrize("kit", [BLUE, YELLOW])
def test_referee_votes_alone_change_nothing(kit: NDArray[np.uint8]) -> None:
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
    crops = {TRACK: [RED] * 5, REFEREE: [RED] * 5}
    assert find_referees(votes, crops, KITS, FPS, CFG) == found


def test_recovered_referee_does_not_recover_others() -> None:
    votes = {1: Counter({P: 90, R: 10}), 2: Counter({P: 100})}
    assert find_referees(votes, {1: [RED] * 5, 2: [RED] * 5}, KITS, FPS, CFG) == {1}


@pytest.mark.parametrize(
    "kits",
    [
        {0: KitColor.BLUE, 1: KitColor.BLUE},
        {0: KitColor.BLUE},
        {1: KitColor.BLUE},
        {},
    ],
)
def test_team_kits_that_are_equal_or_unknown_change_nothing(kits: dict[int, KitColor]) -> None:
    assert _find([RED] * 5, {P: 60, R: 40}, referee=([RED] * 5, 100), kits=kits) == set()


def test_goalkeeper_in_an_odd_kit_stays_a_goalkeeper() -> None:
    assert _find([RED] * 5, {G: 60, R: 40}, referee=([RED] * 5, 100)) == set()


@pytest.mark.parametrize(
    ("crops", "found"),
    [
        ([RED, RED, BLUE, WHITE], {TRACK}),  # exactly half
        ([RED, RED, BLUE, WHITE, BLACK], set()),  # most voted, but less than half
        ([RED, EMPTY, EMPTY], {TRACK}),  # empty crops have no colour and do not count
        ([EMPTY], set()),
        ([], set()),
    ],
)
def test_odd_kit_needs_half_of_the_crops(crops: list[NDArray[np.uint8]], found: set[int]) -> None:
    assert _find(crops, {P: 60, R: 40}) == found


@pytest.mark.parametrize("other", [BLUE, WHITE])
def test_tied_kit_colours_change_nothing(other: NDArray[np.uint8]) -> None:
    for crops in ([RED, other], [other, RED]):
        assert _find(crops, {P: 60, R: 40}) == set()


def test_majority_referee_with_tied_kit_colours_is_no_reference() -> None:
    assert _find([RED] * 5, {P: 100}, referee=([RED, BLACK], 100)) == set()


def test_track_without_crops_changes_nothing() -> None:
    assert find_referees({1: Counter({P: 60, R: 40})}, {}, KITS, FPS, CFG) == set()


def test_clip_without_any_referee_changes_nothing() -> None:
    votes = {1: Counter({P: 100}), 2: Counter({P: 100}), 3: Counter({G: 100})}
    crops = {1: [BLUE] * 5, 2: [RED] * 5}
    assert find_referees(votes, crops, KITS, FPS, CFG) == set()
