import numpy as np
import pytest

from futbol_eye.config import MetricsConfig
from futbol_eye.domain.types import Role
from futbol_eye.metrics.kinematics import TrackSeries
from futbol_eye.metrics.summary import build_clip_stats

CFG = MetricsConfig()
FPS = 25.0


def _track(n: int, speed_ms: float = 4.0, reliable: bool = True, edge: bool = False) -> TrackSeries:
    xy = np.column_stack([10.0 + speed_ms * np.arange(n) / FPS, np.full(n, 30.0)])
    return TrackSeries(
        frames=np.arange(n, dtype=np.int64),
        pitch_xy=xy,
        reliable=np.full(n, reliable),
        touches_edge=np.full(n, edge),
    )


def _n(seconds: float) -> int:
    return round(seconds * FPS)


def test_summary_excludes_tracks_under_3s() -> None:
    series = {1: _track(_n(3.0)), 2: _track(_n(3.0) - 1), 3: _track(_n(5.0))}
    teams = {1: 0, 2: 0, 3: 0}
    roles = dict.fromkeys(series, Role.PLAYER)
    stats = build_clip_stats(series, teams, roles, [], FPS, CFG)
    assert {t.track_id for t in stats.tracks} == {1, 3}  # exactly 3.0 s is kept


def test_summary_sorted_by_team_then_visible_time() -> None:
    series = {1: _track(_n(4)), 2: _track(_n(6)), 3: _track(_n(5)), 4: _track(_n(7))}
    teams = {1: 1, 2: 0, 3: 1, 4: 0}
    roles = dict.fromkeys(series, Role.PLAYER)
    stats = build_clip_stats(series, teams, roles, [0, 0, 1], FPS, CFG)
    assert [t.track_id for t in stats.tracks] == [4, 2, 3, 1]
    assert stats.possession == {0: 2 / 3, 1: 1 / 3}


def test_max_speed_none_when_never_shown() -> None:
    series = {1: _track(_n(4), reliable=False), 2: _track(_n(4), edge=True)}
    teams = {1: 0, 2: 0}
    roles = dict.fromkeys(series, Role.PLAYER)
    stats = build_clip_stats(series, teams, roles, [], FPS, CFG)
    for row in stats.tracks:
        assert row.max_speed_kmh is None
    by_id = {t.track_id: t for t in stats.tracks}
    assert by_id[1].distance_m is None  # no reliable step: hidden, not 0
    assert by_id[2].distance_m is not None
    assert by_id[2].distance_m > 0


def test_moving_track_has_speed_and_distance() -> None:
    stats = build_clip_stats({1: _track(_n(5))}, {1: 0}, {1: Role.GOALKEEPER}, [], FPS, CFG)
    row = stats.tracks[0]
    assert row.max_speed_kmh is not None
    assert abs(row.max_speed_kmh - 4.0 * 3.6) < 0.5
    assert row.distance_m is not None
    assert abs(row.distance_m - 4.0 * (_n(5) - 1) / FPS) < 0.5
    assert row.visible_s == 5.0
    assert row.role is Role.GOALKEEPER


def test_stationary_track_has_zero_distance() -> None:
    series = {1: _track(_n(4), speed_ms=0.0)}
    stats = build_clip_stats(series, {1: 0}, {1: Role.PLAYER}, [], FPS, CFG)
    assert stats.tracks[0].distance_m == 0.0


def test_referees_excluded_from_team_rows() -> None:
    series = {1: _track(_n(4)), 2: _track(_n(4)), 3: _track(_n(4)), 4: _track(_n(4))}
    teams = {1: 0, 2: 0, 3: 0}  # 4 has no team
    roles = {1: Role.PLAYER, 2: Role.REFEREE, 3: Role.BALL, 4: Role.PLAYER}
    stats = build_clip_stats(series, teams, roles, [], FPS, CFG)
    assert [t.track_id for t in stats.tracks] == [1]


def test_invalid_fps_rejected() -> None:
    with pytest.raises(ValueError, match="fps"):
        build_clip_stats({}, {}, {}, [], 0.0, CFG)


def test_single_sample_track_has_no_distance() -> None:
    cfg = MetricsConfig(summary_min_visible_s=0.01)
    stats = build_clip_stats({1: _track(1)}, {1: 0}, {1: Role.PLAYER}, [], FPS, cfg)
    assert stats.tracks[0].distance_m is None
