"""Naming of kit colours and the vote of each team."""

import cv2
import numpy as np
import pytest

from futbol_eye.config import TeamsConfig
from futbol_eye.domain.types import KitColor
from futbol_eye.teams.kit_color import crop_kit_color, team_kit_colors

CFG = TeamsConfig()


def _crop(h: int, s: int, v: int) -> np.ndarray:
    hsv = np.full((8, 6, 3), (h, s, v), dtype=np.uint8)
    return np.asarray(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), dtype=np.uint8)


@pytest.mark.parametrize(
    ("hsv", "name"),
    [
        ((108, 200, 50), KitColor.BLACK),
        ((0, 0, 70), KitColor.BLACK),
        ((0, 0, 109), KitColor.BLACK),
        ((0, 0, 112), KitColor.WHITE),
        ((108, 30, 230), KitColor.WHITE),
        ((0, 200, 200), KitColor.RED),
        ((175, 200, 200), KitColor.RED),
        ((12, 200, 200), KitColor.ORANGE),
        ((35, 200, 200), KitColor.YELLOW),
        ((60, 200, 200), KitColor.GREEN),
        ((108, 200, 200), KitColor.BLUE),
        ((140, 200, 200), KitColor.PURPLE),
        ((165, 200, 200), KitColor.RED),  # 15 from red over the end of the scale, 20 from purple
    ],
)
def test_crop_gets_the_nearest_kit_colour(hsv: tuple[int, int, int], name: KitColor) -> None:
    assert crop_kit_color(_crop(*hsv), CFG) is name


def test_median_ignores_a_minority_of_other_pixels() -> None:
    crop = _crop(108, 200, 200)
    crop[:3] = 255  # a white number over 3 of 8 rows
    assert crop_kit_color(crop, CFG) is KitColor.BLUE


def test_grass_and_head_around_the_shirt_are_ignored() -> None:
    crop = np.repeat(np.repeat(_crop(60, 200, 120), 2, axis=0), 2, axis=1)  # 16 x 12, all grass
    crop[4:12, 3:9] = _crop(108, 200, 200)[0, 0]  # the shirt covers only a quarter of it
    assert crop_kit_color(crop, CFG) is KitColor.BLUE


def test_one_pixel_crop_is_named() -> None:
    assert crop_kit_color(_crop(0, 200, 200)[:1, :1], CFG) is KitColor.RED


def test_empty_crop_has_no_kit_colour() -> None:
    assert crop_kit_color(np.empty((0, 0, 3), dtype=np.uint8), CFG) is None


def test_each_team_gets_its_most_voted_colour() -> None:
    red, blue, white = _crop(0, 200, 200), _crop(108, 200, 200), _crop(0, 0, 230)
    crops = {1: [red, white], 2: [red], 3: [blue, blue, white], 4: [white, white, white]}
    out = team_kit_colors(crops, {1: 0, 2: 0, 3: 1}, CFG)  # track 4 has no team
    assert out == {0: KitColor.RED, 1: KitColor.BLUE}


def test_team_without_a_usable_crop_is_left_out() -> None:
    empty = np.empty((0, 0, 3), dtype=np.uint8)
    assert team_kit_colors({1: [empty], 2: []}, {1: 0, 2: 1}, CFG) == {}


def test_vote_tie_does_not_depend_on_the_track_order() -> None:
    red, blue = [_crop(0, 200, 200)], [_crop(108, 200, 200)]
    one = team_kit_colors({1: red, 2: blue}, {1: 0, 2: 0}, CFG)
    assert team_kit_colors({2: blue, 1: red}, {1: 0, 2: 0}, CFG) == one
