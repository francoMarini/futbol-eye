from futbol_eye.config import RenderConfig
from futbol_eye.render.palette import BALL_COLOR, REFEREE_COLOR, TEAM_COLORS, bgr_to_hex


def test_palette_comes_from_render_config_defaults() -> None:
    cfg = RenderConfig()
    assert cfg.team_colors_bgr == TEAM_COLORS
    assert cfg.referee_color_bgr == REFEREE_COLOR
    assert cfg.ball_color_bgr == BALL_COLOR


def test_bgr_to_hex_swaps_channels() -> None:
    assert bgr_to_hex((255, 140, 0)) == "#008cff"
    assert bgr_to_hex((0, 0, 0)) == "#000000"
