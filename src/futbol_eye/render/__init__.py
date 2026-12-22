"""Rendering primitives: frame annotation, H.264 encoding, output schemas and heatmap PNG."""

from futbol_eye.render.annotate import draw_frame, possession_bar_extents
from futbol_eye.render.encode import H264Writer, build_ffmpeg_args
from futbol_eye.render.heatmap_png import write_heatmap_png
from futbol_eye.render.palette import (
    BALL_COLOR,
    REFEREE_COLOR,
    TeamColors,
    bgr_to_hex,
    team_colors,
)
from futbol_eye.render.schemas import (
    SCHEMA_VERSION,
    ClipInfo,
    ModelsInfo,
    PitchSize,
    RadarBall,
    RadarDoc,
    RadarFrame,
    RadarPlayer,
    StatsDoc,
    TrackDoc,
)

__all__ = [
    "BALL_COLOR",
    "REFEREE_COLOR",
    "SCHEMA_VERSION",
    "ClipInfo",
    "H264Writer",
    "ModelsInfo",
    "PitchSize",
    "RadarBall",
    "RadarDoc",
    "RadarFrame",
    "RadarPlayer",
    "StatsDoc",
    "TeamColors",
    "TrackDoc",
    "bgr_to_hex",
    "build_ffmpeg_args",
    "draw_frame",
    "possession_bar_extents",
    "team_colors",
    "write_heatmap_png",
]
