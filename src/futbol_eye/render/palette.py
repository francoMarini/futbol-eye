"""Colours of the output: which one each team is drawn in, and readable text on top of it.

The colour values are defined once, in `futbol_eye.config.RenderConfig`.
"""

from __future__ import annotations

from collections.abc import Mapping

from futbol_eye.config import BgrColor, RenderConfig
from futbol_eye.domain.types import KitColor

_DEFAULTS = RenderConfig()

REFEREE_COLOR: BgrColor = _DEFAULTS.referee_color_bgr
BALL_COLOR: BgrColor = _DEFAULTS.ball_color_bgr

# Colours of team 0 and team 1.
TeamColors = tuple[BgrColor, BgrColor]

# WCAG 2.2 relative luminance and contrast ratio.
_CHANNEL_MAX = 255
_BGR_LUMINANCE = (0.0722, 0.7152, 0.2126)
_LINEAR_BELOW = 0.04045
_LINEAR_SLOPE = 12.92
_GAMMA_OFFSET = 0.055
_GAMMA = 2.4
_CONTRAST_OFFSET = 0.05


def bgr_to_hex(color: BgrColor) -> str:
    """CSS hex string ("#rrggbb") of an OpenCV BGR colour."""
    b, g, r = color
    return f"#{r:02x}{g:02x}{b:02x}"


def team_colors(kits: Mapping[int, KitColor], cfg: RenderConfig) -> TeamColors:
    """Display colours of teams 0 and 1 from their kit colours.

    Both teams take the fallback pair when a kit is missing or both kits have the same name.
    """
    first, second = kits.get(0), kits.get(1)
    if first is None or second is None or first is second:
        return cfg.fallback_team_colors_bgr
    return cfg.kit_colors_bgr.of(first), cfg.kit_colors_bgr.of(second)


def _luminance(color: BgrColor) -> float:
    total = 0.0
    for channel, weight in zip(color, _BGR_LUMINANCE, strict=True):
        c = channel / _CHANNEL_MAX
        linear = (
            c / _LINEAR_SLOPE
            if c <= _LINEAR_BELOW
            else ((c + _GAMMA_OFFSET) / (1 + _GAMMA_OFFSET)) ** _GAMMA
        )
        total += weight * linear
    return total


def contrast_ratio(a: BgrColor, b: BgrColor) -> float:
    """WCAG contrast ratio of two colours, from 1 (same luminance) to 21 (black on white)."""
    dark, light = sorted((_luminance(a), _luminance(b)))
    return (light + _CONTRAST_OFFSET) / (dark + _CONTRAST_OFFSET)


def label_text_color(background: BgrColor, cfg: RenderConfig) -> BgrColor:
    """The configured dark or light text colour, whichever reads better on `background`."""
    return max(
        (cfg.label_dark_text_bgr, cfg.label_light_text_bgr),
        key=lambda text: contrast_ratio(text, background),
    )
