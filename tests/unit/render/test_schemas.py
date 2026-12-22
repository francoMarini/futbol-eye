import json

import pytest
from pydantic import ValidationError

from futbol_eye.domain.types import HomographyStatus, Role
from futbol_eye.metrics.summary import ClipStats, TrackStats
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
)

TEAM_COLORS = ("#ffe100", "#008cff")
POLY = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))


def _doc() -> RadarDoc:
    return RadarDoc(
        fps=25.0,
        pitch=PitchSize(length_m=105.0, width_m=68.0),
        team_colors=TEAM_COLORS,
        frames=[
            RadarFrame(
                t=0.0,
                status=HomographyStatus.RELIABLE,
                camera_polygon=POLY,
                players=[RadarPlayer(id=3, team=0, role=Role.PLAYER, x=10.0, y=20.0)],
                ball=RadarBall(x=1.0, y=2.0, interpolated=True),
            ),
            RadarFrame(
                t=0.04,
                status=HomographyStatus.LOST,
                camera_polygon=None,
                players=[],
                ball=None,
            ),
        ],
    )


def test_radar_doc_round_trip() -> None:
    doc = _doc()
    again = RadarDoc.model_validate_json(doc.model_dump_json())
    assert again == doc
    raw = json.loads(doc.model_dump_json())
    assert raw["schema_version"] == SCHEMA_VERSION == "1"
    assert raw["frames"][0]["status"] == "reliable"
    assert raw["frames"][0]["players"][0]["role"] == "player"
    assert raw["frames"][1]["camera_polygon"] is None


def test_radar_doc_round_trips_referee_and_unassigned_without_team() -> None:
    players = [
        RadarPlayer(id=7, role=Role.REFEREE, x=50.0, y=30.0),
        RadarPlayer(id=8, team=None, role=Role.PLAYER, x=40.0, y=10.0),
        RadarPlayer(id=9, team=1, role=Role.GOALKEEPER, x=2.0, y=34.0),
    ]
    doc = RadarDoc(
        fps=25.0,
        pitch=PitchSize(length_m=105.0, width_m=68.0),
        team_colors=TEAM_COLORS,
        frames=[
            RadarFrame(
                t=0.0,
                status=HomographyStatus.RELIABLE,
                camera_polygon=POLY,
                players=players,
                ball=None,
            )
        ],
    )
    again = RadarDoc.model_validate_json(doc.model_dump_json())
    assert again == doc
    raw = json.loads(doc.model_dump_json())
    assert [p["team"] for p in raw["frames"][0]["players"]] == [None, None, 1]


def test_radar_doc_rejects_nan() -> None:
    with pytest.raises(ValidationError):
        RadarPlayer(id=1, team=0, role=Role.PLAYER, x=float("nan"), y=0.0)
    with pytest.raises(ValidationError):
        RadarBall(x=float("inf"), y=0.0, interpolated=False)
    with pytest.raises(ValidationError):
        RadarDoc.model_validate_json(
            '{"fps": NaN, "pitch": {"length_m": 105, "width_m": 68}, '
            '"team_colors": ["#ffe100", "#008cff"], "frames": []}'
        )


def test_radar_frame_rejects_bad_polygon_status_role_and_extras() -> None:
    base = {"t": 0.0, "status": "reliable", "players": [], "ball": None}
    with pytest.raises(ValidationError):
        RadarFrame.model_validate({**base, "camera_polygon": [[0, 0], [1, 1], [2, 2]]})
    with pytest.raises(ValidationError):
        RadarFrame.model_validate({**base, "status": "great", "camera_polygon": None})
    with pytest.raises(ValidationError):
        RadarFrame.model_validate({**base, "camera_polygon": None, "extra": 1})
    with pytest.raises(ValidationError):
        RadarPlayer.model_validate({"id": 1, "team": 0, "role": "coach", "x": 0, "y": 0})


def test_docs_are_frozen() -> None:
    with pytest.raises(ValidationError):
        _doc().fps = 30.0  # type: ignore[misc]


def test_stats_doc_round_trip_from_clip_stats() -> None:
    stats = ClipStats(
        tracks=(
            TrackStats(1, 0, Role.PLAYER, 5.0, 12.5, 20.0),
            TrackStats(2, 1, Role.GOALKEEPER, 4.0, None, None),
        ),
        possession={0: 0.6, 1: 0.4},
    )
    doc = StatsDoc.from_clip_stats(
        stats,
        clip=ClipInfo(duration_s=10.0, fps=25.0, width=1280, height=720),
        models=ModelsInfo(detector="d", pitch="p", siglip="s"),
        team_colors=TEAM_COLORS,
        pipeline_version="0.1.0",
        processing_seconds=3.5,
    )
    again = StatsDoc.model_validate_json(doc.model_dump_json())
    assert again == doc
    assert again.possession == {0: 0.6, 1: 0.4}
    assert again.tracks[1].distance_m is None
    assert again.schema_version == "1"
    assert json.loads(doc.model_dump_json())["team_colors"] == list(TEAM_COLORS)


def test_stats_doc_rejects_nan_speed() -> None:
    with pytest.raises(ValidationError):
        StatsDoc.model_validate(
            {
                "clip": {"duration_s": 1, "fps": 25, "width": 10, "height": 10},
                "models": {"detector": "d", "pitch": "p", "siglip": "s"},
                "pipeline_version": "x",
                "tracks": [
                    {
                        "track_id": 1,
                        "team": 0,
                        "role": "player",
                        "visible_s": 1.0,
                        "distance_m": 1.0,
                        "max_speed_kmh": float("nan"),
                    }
                ],
                "possession": {},
                "team_colors": TEAM_COLORS,
                "processing_seconds": 1.0,
            }
        )


@pytest.mark.parametrize("colors", [("#ffe100",), ("ffe100", "#008cff"), ("#FFE100", "#008cff")])
def test_team_colours_are_two_lower_case_hex_strings(colors: tuple[str, ...]) -> None:
    raw = {**_doc().model_dump(), "team_colors": colors}
    with pytest.raises(ValidationError, match="team_colors"):
        RadarDoc.model_validate(raw)
