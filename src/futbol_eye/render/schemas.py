"""Pydantic output documents: radar frames and clip statistics."""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, NonNegativeFloat, PositiveFloat, PositiveInt

from futbol_eye.domain.types import HomographyStatus, Role
from futbol_eye.metrics.summary import ClipStats

SCHEMA_VERSION: Literal["1"] = "1"

Point = tuple[float, float]
Polygon = Annotated[tuple[Point, Point, Point, Point], Field(description="4 [x, y] points")]

HexColor = Annotated[
    str, Field(pattern=r"^#[0-9a-f]{6}$", description="CSS colour, lower case #rrggbb")
]
TeamHexColors = Annotated[
    tuple[HexColor, HexColor],
    Field(description="Colours of team 0 and team 1 in the annotated video"),
]


class _Doc(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid", frozen=True)


class PitchSize(_Doc):
    length_m: PositiveFloat
    width_m: PositiveFloat


class RadarPlayer(_Doc):
    """One tracked person on the radar.

    `team` is None for referees (drawn in the referee colour, spec §7.8) and for tracks that
    have no team assignment.
    """

    id: int
    team: int | None = None
    role: Role
    x: float
    y: float


class RadarBall(_Doc):
    x: float
    y: float
    interpolated: bool


class RadarFrame(_Doc):
    t: NonNegativeFloat
    status: HomographyStatus
    camera_polygon: Polygon | None
    players: list[RadarPlayer]
    ball: RadarBall | None


class RadarDoc(_Doc):
    schema_version: Literal["1"] = SCHEMA_VERSION
    fps: PositiveFloat
    pitch: PitchSize
    team_colors: TeamHexColors
    frames: list[RadarFrame]


class ClipInfo(_Doc):
    """Source clip properties. `width` and `height` are the source frame size.

    The annotated MP4 is at the processing size instead: downscaled to `processing_height`
    when the source is taller, plus at most 1 px of padding per odd dimension (see
    `render.encode`).
    """

    duration_s: NonNegativeFloat
    fps: PositiveFloat
    width: PositiveInt
    height: PositiveInt


class ModelsInfo(_Doc):
    """Weights in use. `pitch` is "disabled" when the pitch model is off."""

    detector: str
    pitch: str
    siglip: str


class TrackDoc(_Doc):
    """One track. Distance and speed are None when not measured, as without the pitch model."""

    track_id: int
    team: int
    role: Role
    visible_s: NonNegativeFloat
    distance_m: NonNegativeFloat | None
    max_speed_kmh: NonNegativeFloat | None


class StatsDoc(_Doc):
    schema_version: Literal["1"] = SCHEMA_VERSION
    clip: ClipInfo
    models: ModelsInfo
    pipeline_version: str
    tracks: list[TrackDoc]
    possession: dict[int, float]
    team_colors: TeamHexColors
    processing_seconds: NonNegativeFloat

    @classmethod
    def from_clip_stats(  # noqa: PLR0913 - one argument per part of the document
        cls,
        stats: ClipStats,
        *,
        clip: ClipInfo,
        models: ModelsInfo,
        team_colors: tuple[str, str],
        pipeline_version: str,
        processing_seconds: float,
    ) -> Self:
        return cls(
            clip=clip,
            models=models,
            pipeline_version=pipeline_version,
            tracks=[
                TrackDoc(
                    track_id=t.track_id,
                    team=t.team,
                    role=t.role,
                    visible_s=t.visible_s,
                    distance_m=t.distance_m,
                    max_speed_kmh=t.max_speed_kmh,
                )
                for t in stats.tracks
            ],
            possession=dict(stats.possession),
            team_colors=team_colors,
            processing_seconds=processing_seconds,
        )


__all__ = [
    "SCHEMA_VERSION",
    "ClipInfo",
    "ModelsInfo",
    "PitchSize",
    "RadarBall",
    "RadarDoc",
    "RadarFrame",
    "RadarPlayer",
    "StatsDoc",
    "TrackDoc",
]
