import numpy as np
import pytest

from futbol_eye.config import MetricsConfig
from futbol_eye.domain.types import FloatArray
from futbol_eye.metrics.possession import PlayerSnapshot, PossessionTracker, possession_shares

CFG = MetricsConfig()
RADIUS = CFG.possession_radius_m


def _xy(x: float, y: float) -> FloatArray:
    return np.array([x, y], dtype=np.float64)


def _player(
    track_id: int,
    team: int,
    pitch: tuple[float, float] | None,
    image: tuple[float, float] = (0.0, 0.0),
    box_h: float = 100.0,
) -> PlayerSnapshot:
    return PlayerSnapshot(
        track_id=track_id,
        team=team,
        pitch_xy=None if pitch is None else _xy(*pitch),
        image_xy=_xy(*image),
        box_height_px=box_h,
    )


def test_nearest_player_within_radius_gets_possession() -> None:
    t = PossessionTracker(CFG)
    players = [_player(1, 0, (10.0, 10.0)), _player(2, 1, (10.5, 10.0))]
    assert t.update(_xy(10.4, 10.0), None, players) == 1


def test_ball_exactly_at_radius_counts_as_near() -> None:
    t = PossessionTracker(CFG)
    assert t.update(_xy(10.0 + RADIUS, 10.0), None, [_player(1, 1, (10.0, 10.0))]) == 1


def test_ball_just_outside_radius_is_not_near() -> None:
    t = PossessionTracker(CFG)
    assert t.update(_xy(10.0 + RADIUS + 0.01, 10.0), None, [_player(1, 1, (10.0, 10.0))]) is None


def test_no_one_near_keeps_last_team() -> None:
    t = PossessionTracker(CFG)
    assert t.update(_xy(10.0, 10.0), None, [_player(1, 1, (10.0, 10.0))]) == 1
    assert t.update(_xy(50.0, 50.0), None, [_player(1, 1, (10.0, 10.0))]) == 1
    assert t.update(None, None, []) == 1


def test_no_one_ever_near_is_none() -> None:
    t = PossessionTracker(CFG)
    assert t.update(_xy(50.0, 50.0), None, [_player(1, 0, (10.0, 10.0))]) is None
    assert t.update(None, None, [_player(1, 0, (10.0, 10.0))]) is None


def test_tie_breaks_by_lowest_track_id() -> None:
    t = PossessionTracker(CFG)
    players = [_player(7, 1, (9.0, 10.0)), _player(3, 0, (11.0, 10.0))]
    assert t.update(_xy(10.0, 10.0), None, players) == 0


def test_pixel_fallback_without_homography() -> None:
    t = PossessionTracker(CFG)
    reach = CFG.possession_radius_box_heights * 100.0
    near = _player(1, 0, None, image=(500.0, 500.0), box_h=100.0)
    assert t.update(None, _xy(500.0 + reach, 500.0), [near]) == 0  # boundary inclusive
    far = _player(2, 1, None, image=(0.0, 0.0), box_h=100.0)
    t2 = PossessionTracker(CFG)
    assert t2.update(None, _xy(reach + 1.0, 0.0), [far]) is None


def test_pixel_threshold_scales_with_each_players_box_height() -> None:
    t = PossessionTracker(CFG)
    small = _player(1, 0, None, image=(0.0, 0.0), box_h=10.0)
    big = _player(2, 1, None, image=(60.0, 0.0), box_h=200.0)
    # ball 30 px from both: small's reach is 10 px, big's reach is 200 px
    assert t.update(None, _xy(30.0, 0.0), [small, big]) == 1


def test_pitch_mode_falls_back_to_pixels_when_no_player_qualifies() -> None:
    t = PossessionTracker(CFG)
    players = [
        _player(1, 0, None, image=(100.0, 100.0), box_h=100.0),  # no pitch position
        _player(2, 1, None, image=(900.0, 900.0), box_h=100.0),
    ]
    assert t.update(_xy(10.0, 10.0), _xy(110.0, 100.0), players) == 0


def test_pitch_far_but_pixel_near_stays_sticky_not_pixel_awarded() -> None:
    players = [
        _player(1, 0, (50.0, 50.0), image=(100.0, 100.0)),
        _player(2, 1, (60.0, 60.0), image=(105.0, 100.0)),
    ]
    t = PossessionTracker(CFG)
    assert t.update(_xy(10.0, 10.0), _xy(100.0, 100.0), players) is None
    assert t.update(_xy(50.0, 50.0), None, players) == 0
    assert t.update(_xy(10.0, 10.0), _xy(105.0, 100.0), players) == 0  # still sticky, not 1


def test_pixel_tie_breaks_by_lowest_track_id() -> None:
    t = PossessionTracker(CFG)
    players = [
        _player(9, 1, None, image=(90.0, 0.0)),
        _player(4, 0, None, image=(110.0, 0.0)),
    ]
    assert t.update(None, _xy(100.0, 0.0), players) == 0


def test_pitch_mode_does_not_use_pixels_when_a_player_qualifies() -> None:
    t = PossessionTracker(CFG)
    players = [
        _player(1, 0, (10.0, 10.0), image=(900.0, 900.0)),
        _player(2, 1, (40.0, 40.0), image=(100.0, 100.0)),
    ]
    assert t.update(_xy(10.0, 10.0), _xy(100.0, 100.0), players) == 0


def test_non_finite_positions_are_treated_as_missing() -> None:
    t = PossessionTracker(CFG)
    bad = _player(1, 0, (float("nan"), 0.0), image=(float("inf"), 0.0))
    assert t.update(_xy(0.0, 0.0), _xy(0.0, 0.0), [bad]) is None
    assert t.update(_xy(float("nan"), 0.0), None, [_player(2, 1, (0.0, 0.0))]) is None


def test_sticky_across_empty_frames_and_changes_on_new_owner() -> None:
    t = PossessionTracker(CFG)
    assert t.update(_xy(1.0, 1.0), None, [_player(1, 0, (1.0, 1.0))]) == 0
    assert t.update(_xy(1.0, 1.0), None, []) == 0
    assert t.update(_xy(20.0, 1.0), None, [_player(2, 1, (20.0, 1.0))]) == 1


def test_owner_is_the_nearest_player_in_reach() -> None:
    t = PossessionTracker(CFG)
    assert t.owner_id is None  # before any frame
    players = [_player(7, 0, (10.0, 10.0)), _player(8, 1, (10.5, 10.0))]
    assert t.update(_xy(10.4, 10.0), None, players) == 1
    assert t.owner_id == 8


def test_owner_in_pixel_mode() -> None:
    t = PossessionTracker(CFG)
    assert t.update(None, _xy(5.0, 0.0), [_player(7, 0, None, box_h=100.0)]) == 0
    assert t.owner_id == 7


def test_nobody_owns_the_ball_during_a_pass_while_the_team_stays() -> None:
    t = PossessionTracker(CFG)
    passer, receiver = _player(1, 1, (10.0, 10.0)), _player(2, 1, (30.0, 10.0))
    seen = []
    for x in (10.0, 20.0, 30.0):
        team = t.update(_xy(x, 10.0), None, [passer, receiver])
        seen.append((team, t.owner_id))
    assert seen == [(1, 1), (1, None), (1, 2)]


def test_nobody_owns_a_missing_ball_while_the_team_stays() -> None:
    t = PossessionTracker(CFG)
    players = [_player(1, 1, (10.0, 10.0))]
    t.update(_xy(10.0, 10.0), None, players)
    assert t.update(None, None, players) == 1
    assert t.owner_id is None


@pytest.mark.parametrize("height", [0.0, -5.0, float("nan"), float("inf")])
def test_rejects_non_positive_box_height(height: float) -> None:
    with pytest.raises(ValueError, match="box_height_px"):
        _player(1, 0, None, box_h=height)


def test_rejects_wrong_shapes() -> None:
    with pytest.raises(ValueError, match="pitch_xy"):
        PlayerSnapshot(1, 0, np.zeros(3), _xy(0.0, 0.0), 10.0)
    with pytest.raises(ValueError, match="image_xy"):
        PlayerSnapshot(1, 0, None, np.zeros((2, 2)), 10.0)
    t = PossessionTracker(CFG)
    with pytest.raises(ValueError, match="ball_pitch"):
        t.update(np.zeros(3), None, [])
    with pytest.raises(ValueError, match="ball_image"):
        t.update(None, np.zeros(3), [])


def test_shares_sum_to_one() -> None:
    shares = possession_shares([0, 0, 1, None, 0, 1, None])
    assert shares == pytest.approx({0: 0.6, 1: 0.4})
    assert sum(shares.values()) == pytest.approx(1.0)


def test_shares_empty_when_no_possession() -> None:
    assert possession_shares([None, None]) == {}
    assert possession_shares([]) == {}
