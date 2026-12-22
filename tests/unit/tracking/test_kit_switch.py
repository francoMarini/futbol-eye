"""Where a track moves to a person in another kit, read from the shirt colour of its boxes."""

from collections import Counter

import pytest

from futbol_eye.config import TrackingConfig
from futbol_eye.domain.types import KitColor
from futbol_eye.tracking.kit_switch import clip_kits, find_switches

CFG = TrackingConfig()
FPS = 25.0
SIDE = 15  # 0.6 s at 25 fps
BLUE, YELLOW, BLACK = KitColor.BLUE, KitColor.YELLOW, KitColor.BLACK
GREEN, RED, WHITE = KitColor.GREEN, KitColor.RED, KitColor.WHITE
KITS = frozenset({BLUE, YELLOW, BLACK})


def _switches(colors: list[KitColor | None], fps: float = FPS) -> list[int]:
    return find_switches(colors, KITS, fps, CFG)


def test_clean_switch() -> None:
    assert _switches([BLACK] * 40 + [YELLOW] * 30) == [40]


def test_two_switches() -> None:
    assert _switches([BLUE] * 80 + [YELLOW] * 60 + [BLACK] * 20) == [80, 140]


def test_part_before_a_switch_is_searched_again() -> None:
    assert _switches([BLUE] * 20 + [YELLOW] * 60 + [BLACK] * 80) == [20, 80]


def test_switch_there_and_back() -> None:
    assert _switches([BLUE] * 80 + [YELLOW] * 60 + [BLUE] * 20) == [80, 140]


def test_short_visit_to_another_kit_and_back_is_missed() -> None:
    # Known limit: no single change point leaves two sides with different, clear majorities.
    assert _switches([BLUE] * 80 + [YELLOW] * 20 + [BLUE] * 60) == []


@pytest.mark.parametrize("colors", [[], [None] * 60, [BLUE], [BLUE] * 200])
def test_no_switch(colors: list[KitColor | None]) -> None:
    assert _switches(colors) == []


def test_short_flicker_does_not_split() -> None:
    assert _switches([BLUE] * 50 + [YELLOW] * 5 + [BLUE] * 50) == []


@pytest.mark.parametrize(
    ("frames", "cut"),
    [
        (SIDE, 60),
        (SIDE - 1, 59),  # the shortest side then takes boxes of the other kit
        (11, 56),  # 11 of its 15 boxes: still over 70%
        (10, None),
    ],
)
def test_short_side_may_borrow_boxes_of_the_other_kit(frames: int, cut: int | None) -> None:
    n = 60 + frames
    assert _switches([BLUE] * 60 + [YELLOW] * frames) == ([] if cut is None else [cut])
    assert _switches([YELLOW] * frames + [BLUE] * 60) == ([] if cut is None else [n - cut])


@pytest.mark.parametrize(
    ("fps", "frames", "found"),
    [
        (50.0, 30, [90]),
        (50.0, 20, []),
        (10.0, 6, [90]),
        (10.0, 4, []),
        (29.97, 18, [90]),
        (29.97, 12, []),
    ],
)
def test_shortest_time_scales_with_the_frame_rate(
    fps: float, frames: int, found: list[int]
) -> None:
    assert _switches([BLUE] * 90 + [YELLOW] * frames, fps) == found


@pytest.mark.parametrize("shade", [GREEN, RED, None])
def test_colour_that_is_no_kit_of_the_clip_never_splits(shade: KitColor | None) -> None:
    assert _switches([BLUE] * 50 + [shade] * 50) == []
    assert _switches([BLUE] * 50 + [shade] * 50 + [BLUE] * 50) == []


def test_part_starts_at_its_first_box_in_a_kit() -> None:
    colors = [None, *[BLUE] * 20, GREEN, None, *[YELLOW] * 20, None]
    assert _switches(colors) == [23]


def test_boxes_without_a_kit_do_not_count_as_time() -> None:
    assert _switches([BLUE] * 60 + [GREEN] * 30 + [YELLOW] * 10) == []


@pytest.mark.parametrize(("clear", "found"), [(14, [40]), (13, [])])
def test_each_side_needs_a_clear_majority(clear: int, found: list[int]) -> None:
    # 14 of 20 boxes are the 70% that is needed. The noise is spread, so no cut avoids it.
    noise = {2, 5, 8, 11, 14, 17} if clear == 14 else {2, 5, 8, 10, 12, 14, 17}
    side: list[KitColor | None] = [BLACK if i in noise else YELLOW for i in range(20)]
    assert side.count(YELLOW) == clear
    assert _switches([BLUE] * 40 + side) == found


def test_equally_good_change_points_give_the_earliest() -> None:
    # The black box fits neither side, so cutting before or after it scores the same.
    assert _switches([BLUE] * 30 + [BLACK] + [YELLOW] * 30) == [30]


def test_kits_are_the_two_common_shirts_and_the_referees() -> None:
    players = Counter({BLUE: 900, YELLOW: 800, GREEN: 300})
    assert clip_kits(players, Counter({BLACK: 60}), 2, FPS, CFG) == KITS


@pytest.mark.parametrize(
    ("count", "fps", "found"), [(25, 25.0, True), (24, 25.0, False), (25, 50.0, False)]
)
def test_referee_kit_must_be_worn_for_a_second(count: int, fps: float, found: bool) -> None:
    kits = clip_kits(Counter({BLUE: 9, YELLOW: 9}), Counter({BLACK: count}), 2, fps, CFG)
    assert (BLACK in kits) is found


@pytest.mark.parametrize(("red", "found"), [(30, True), (29, False)])
def test_referee_kit_needs_a_tenth_of_the_referee_boxes(red: int, found: bool) -> None:
    referees = Counter({BLACK: 300 - red, RED: red})
    kits = clip_kits(Counter({BLUE: 9, YELLOW: 9}), referees, 2, FPS, CFG)
    assert (RED in kits) is found
    assert BLACK in kits


def test_no_referee_leaves_the_two_common_shirts() -> None:
    assert clip_kits(Counter({BLUE: 9, YELLOW: 8, RED: 7}), Counter(), 2, FPS, CFG) == {
        BLUE,
        YELLOW,
    }


def test_teams_sharing_a_colour_and_an_empty_clip() -> None:
    assert clip_kits(Counter({BLUE: 900}), Counter(), 2, FPS, CFG) == {BLUE}
    assert clip_kits(Counter(), Counter(), 2, FPS, CFG) == frozenset()


def test_equally_common_shirts_do_not_depend_on_the_order_seen() -> None:
    shirts = {BLUE: 5, WHITE: 5, YELLOW: 5}
    kits = clip_kits(Counter(shirts), Counter(), 2, FPS, CFG)
    assert kits == clip_kits(Counter(dict(reversed(shirts.items()))), Counter(), 2, FPS, CFG)
    assert len(kits) == 2
