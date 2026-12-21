"""Shared colour palette, taken from `RenderConfig` defaults.

The colour values are defined once, in `futbol_eye.config.RenderConfig`. The Static Space CSS
reuses them through `bgr_to_hex`.
"""

from __future__ import annotations

from futbol_eye.config import BgrColor, RenderConfig

_DEFAULTS = RenderConfig()

TEAM_COLORS: tuple[BgrColor, BgrColor] = _DEFAULTS.team_colors_bgr
REFEREE_COLOR: BgrColor = _DEFAULTS.referee_color_bgr
BALL_COLOR: BgrColor = _DEFAULTS.ball_color_bgr


def bgr_to_hex(color: BgrColor) -> str:
    """CSS hex string ("#rrggbb") of an OpenCV BGR colour."""
    b, g, r = color
    return f"#{r:02x}{g:02x}{b:02x}"
