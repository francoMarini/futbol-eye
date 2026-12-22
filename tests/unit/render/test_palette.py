import itertools

import cv2
import numpy as np
import pytest

from futbol_eye.config import BgrColor, RenderConfig
from futbol_eye.domain.types import KitColor
from futbol_eye.render.palette import (
    BALL_COLOR,
    REFEREE_COLOR,
    bgr_to_hex,
    contrast_ratio,
    label_text_color,
    team_colors,
)

CFG = RenderConfig()
KITS: dict[str, BgrColor] = {k.value: CFG.kit_colors_bgr.of(k) for k in KitColor}
# Sunlit, plain, shaded and dry grass, BGR.
GRASS: tuple[BgrColor, ...] = ((60, 130, 100), (50, 110, 70), (40, 80, 50), (60, 100, 110))
# CIE76 distance above which two box colours are told apart at a glance.
CLEARLY_DIFFERENT = 30.0
READABLE = 4.5  # WCAG AA for text


def _lab(color: BgrColor) -> np.ndarray:
    pixel = np.array([[color]], dtype=np.float32) / 255.0
    return np.asarray(cv2.cvtColor(pixel, cv2.COLOR_BGR2LAB))[0, 0]


def _difference(a: BgrColor, b: BgrColor) -> float:
    return float(np.linalg.norm(_lab(a) - _lab(b)))


def test_palette_comes_from_render_config_defaults() -> None:
    assert CFG.referee_color_bgr == REFEREE_COLOR
    assert CFG.ball_color_bgr == BALL_COLOR


def test_bgr_to_hex_swaps_channels() -> None:
    assert bgr_to_hex((255, 140, 0)) == "#008cff"
    assert bgr_to_hex((0, 0, 0)) == "#000000"


def test_box_colours_differ_from_each_other_and_from_the_referee() -> None:
    colors = {**KITS, "referee": CFG.referee_color_bgr}
    close = {
        (a, b): round(_difference(colors[a], colors[b]))
        for a, b in itertools.combinations(colors, 2)
        if _difference(colors[a], colors[b]) < CLEARLY_DIFFERENT
    }
    assert close == {}


@pytest.mark.parametrize("name", [*KITS, "referee"])
@pytest.mark.parametrize("grass", GRASS)
def test_box_colours_differ_from_the_pitch(name: str, grass: BgrColor) -> None:
    color = {**KITS, "referee": CFG.referee_color_bgr}[name]
    assert _difference(color, grass) > CLEARLY_DIFFERENT


@pytest.mark.parametrize(
    "color", [*KITS.values(), CFG.referee_color_bgr, *CFG.fallback_team_colors_bgr]
)
def test_label_text_is_readable_on_every_box_colour(color: BgrColor) -> None:
    assert contrast_ratio(label_text_color(color, CFG), color) >= READABLE


def test_label_text_is_dark_on_light_and_light_on_dark_boxes() -> None:
    assert label_text_color((255, 255, 255), CFG) == CFG.label_dark_text_bgr
    assert label_text_color((60, 0, 0), CFG) == CFG.label_light_text_bgr


def test_contrast_ratio_spans_one_to_twenty_one() -> None:
    assert contrast_ratio((9, 9, 9), (9, 9, 9)) == pytest.approx(1.0)
    assert contrast_ratio((0, 0, 0), (255, 255, 255)) == pytest.approx(21.0)
    assert contrast_ratio((255, 255, 255), (0, 0, 0)) == pytest.approx(21.0)


def test_teams_are_drawn_in_their_kit_colours() -> None:
    out = team_colors({0: KitColor.YELLOW, 1: KitColor.BLUE}, CFG)
    assert out == (CFG.kit_colors_bgr.yellow, CFG.kit_colors_bgr.blue)


@pytest.mark.parametrize(
    "kits",
    [
        {0: KitColor.WHITE, 1: KitColor.WHITE},
        {0: KitColor.WHITE},
        {1: KitColor.WHITE},
        {},
    ],
)
def test_both_teams_fall_back_when_kits_do_not_tell_them_apart(kits: dict[int, KitColor]) -> None:
    assert team_colors(kits, CFG) == CFG.fallback_team_colors_bgr
    assert CFG.fallback_team_colors_bgr == ((255, 140, 0), (0, 0, 220))
