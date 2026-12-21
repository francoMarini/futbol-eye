import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from numpy.typing import NDArray

from futbol_eye.ball.recovery import BallTrack, interpolate_gaps, reject_outliers, select_ball
from futbol_eye.config import BallConfig
from futbol_eye.domain.types import Detections, FloatArray, Role

CFG = BallConfig()
FPS = 25.0
DIAG = 1000.0


def _dets(boxes: list[list[float]], conf: list[float], roles: list[Role]) -> Detections:
    return Detections(
        xyxy=np.array(boxes, dtype=np.float64).reshape(-1, 4),
        confidence=np.array(conf, dtype=np.float64),
        roles=tuple(roles),
    )


def _track(n: int, present: dict[int, tuple[float, float]]) -> BallTrack:
    image = np.full((n, 2), np.nan)
    pitch = np.full((n, 2), np.nan)
    for i, (x, y) in present.items():
        image[i] = (x, y)
        pitch[i] = (x / 10.0, y / 10.0)
    return BallTrack(image_xy=image, pitch_xy=pitch, interpolated=np.zeros(n, dtype=np.bool_))


def test_select_ball_picks_highest_confidence() -> None:
    dets = _dets(
        [[0, 0, 10, 10], [100, 100, 120, 120], [5, 5, 9, 9]],
        [0.4, 0.9, 0.99],
        [Role.BALL, Role.BALL, Role.PLAYER],
    )
    centre = select_ball(dets)
    assert centre is not None
    np.testing.assert_allclose(centre, [110.0, 110.0])


def test_select_ball_none_without_ball() -> None:
    assert select_ball(Detections.empty()) is None
    assert select_ball(_dets([[0, 0, 1, 1]], [0.9], [Role.PLAYER])) is None


def test_short_gap_filled_linearly_and_flagged() -> None:
    track = _track(12, {0: (0.0, 0.0), 11: (110.0, 220.0)})
    out = interpolate_gaps(track, FPS, CFG)
    np.testing.assert_allclose(out.image_xy[5], [50.0, 100.0])
    np.testing.assert_allclose(out.pitch_xy[5], [5.0, 10.0])
    assert out.interpolated.tolist() == [False] + [True] * 10 + [False]


def test_gap_longer_than_max_stays_empty() -> None:
    track = _track(32, {0: (0.0, 0.0), 31: (1.0, 1.0)})
    out = interpolate_gaps(track, FPS, CFG)
    assert np.isnan(out.image_xy[1:31]).all()
    assert not out.interpolated.any()


def test_gap_boundary_exactly_max_is_filled_next_is_not() -> None:
    at_limit = interpolate_gaps(_track(27, {0: (0.0, 0.0), 26: (1.0, 1.0)}), FPS, CFG)
    assert at_limit.interpolated.sum() == 25
    over = interpolate_gaps(_track(28, {0: (0.0, 0.0), 27: (1.0, 1.0)}), FPS, CFG)
    assert not over.interpolated.any()
    assert np.isnan(over.image_xy[1:27]).all()


def test_gap_limit_follows_fps() -> None:
    track = _track(12, {0: (0.0, 0.0), 11: (1.0, 1.0)})
    assert interpolate_gaps(track, 10.0, CFG).interpolated.sum() == 10
    assert not interpolate_gaps(track, 9.0, CFG).interpolated.any()


def test_leading_and_trailing_gaps_not_extrapolated() -> None:
    track = _track(10, {3: (1.0, 1.0), 6: (4.0, 4.0)})
    out = interpolate_gaps(track, FPS, CFG)
    assert np.isnan(out.image_xy[:3]).all()
    assert np.isnan(out.image_xy[7:]).all()
    assert out.interpolated.tolist() == [False] * 3 + [False, True, True, False] + [False] * 3


@pytest.mark.parametrize("n", [0, 8])
@pytest.mark.parametrize("op", ["interpolate", "reject"])
def test_empty_and_all_missing_inputs(n: int, op: str) -> None:
    track = BallTrack.missing(n)
    out = (
        interpolate_gaps(track, FPS, CFG)
        if op == "interpolate"
        else reject_outliers(track, FPS, DIAG, CFG)
    )
    assert out.image_xy.shape == (n, 2)
    assert np.isnan(out.image_xy).all()
    assert np.isnan(out.pitch_xy).all()
    assert not out.interpolated.any()


@pytest.mark.parametrize("fps", [0.0, -25.0, float("nan"), float("inf")])
def test_invalid_fps_raises(fps: float) -> None:
    track = _track(5, {0: (0.0, 0.0), 4: (1.0, 1.0)})
    with pytest.raises(ValueError, match="fps"):
        interpolate_gaps(track, fps, CFG)
    with pytest.raises(ValueError, match="fps"):
        reject_outliers(track, fps, DIAG, CFG)


def test_outlier_run_of_three_frames_removed() -> None:
    track = _track(10, {i: (float(i), 0.0) for i in range(10)})
    track.pitch_xy[4:7] = (60.0, 0.0)
    out = reject_outliers(track, FPS, DIAG, CFG)
    assert np.isnan(out.image_xy[4:7]).all()
    assert np.isnan(out.pitch_xy[4:7]).all()
    assert np.isfinite(out.image_xy[[0, 1, 2, 3, 7, 8, 9]]).all()


def test_run_longer_than_limit_is_a_real_move() -> None:
    track = _track(20, {i: (float(i), 0.0) for i in range(20)})
    track.pitch_xy[6:] = (60.0, 0.0)  # teleport: stays there for 14 frames
    out = reject_outliers(track, FPS, DIAG, CFG)
    assert np.isfinite(out.image_xy[6:]).all()
    assert np.isfinite(out.image_xy[:6]).all()


def test_bad_first_sample_does_not_poison_track() -> None:
    track = _track(12, {i: (float(i), 0.0) for i in range(12)})
    track.pitch_xy[0] = (60.0, 0.0)
    out = reject_outliers(track, FPS, DIAG, CFG)
    assert np.isnan(out.image_xy[0]).all()
    assert np.isfinite(out.image_xy[1:]).all()


def test_bad_leading_run_does_not_poison_track() -> None:
    track = _track(16, {i: (float(i), 0.0) for i in range(16)})
    track.pitch_xy[0:2] = (60.0, 0.0)
    out = reject_outliers(track, FPS, DIAG, CFG)
    assert np.isnan(out.image_xy[0:2]).all()
    assert np.isfinite(out.image_xy[2:]).all()


def test_pitch_stays_nan_when_endpoint_has_no_pitch() -> None:
    track = _track(5, {0: (0.0, 0.0), 4: (4.0, 4.0)})
    track.pitch_xy[4] = np.nan
    out = interpolate_gaps(track, FPS, CFG)
    assert out.interpolated[1:4].all()
    assert np.isnan(out.pitch_xy[1:4]).all()
    np.testing.assert_allclose(out.image_xy[2], [2.0, 2.0])


def test_outlier_jump_removed() -> None:
    track = _track(7, {i: (float(i), 0.0) for i in range(7)})
    track.pitch_xy[3] = (40.0, 0.0)
    out = reject_outliers(track, FPS, DIAG, CFG)
    assert np.isnan(out.image_xy[3]).all()
    assert np.isnan(out.pitch_xy[3]).all()
    assert np.isfinite(out.image_xy[[0, 1, 2, 4, 5, 6]]).all()


def test_outlier_image_space_fallback_without_pitch() -> None:
    track = _track(6, {i: (float(i), 0.0) for i in range(6)})
    track.pitch_xy[:] = np.nan
    track.image_xy[2] = (500.0, 0.0)
    out = reject_outliers(track, FPS, DIAG, CFG)
    assert np.isnan(out.image_xy[2]).all()
    assert np.isfinite(out.image_xy[[0, 1, 3, 4, 5]]).all()


def test_edge_outliers_removed_clean_edges_kept() -> None:
    first = _track(6, {i: (float(i), 0.0) for i in range(6)})
    first.pitch_xy[0] = (60.0, 0.0)
    out = reject_outliers(first, FPS, DIAG, CFG)
    assert np.isnan(out.image_xy[0]).all()
    assert np.isfinite(out.image_xy[1:]).all()
    last = _track(6, {i: (float(i), 0.0) for i in range(6)})
    last.pitch_xy[5] = (60.0, 0.0)
    out = reject_outliers(last, FPS, DIAG, CFG)
    assert np.isnan(out.image_xy[5]).all()
    assert np.isfinite(out.image_xy[:5]).all()


def test_clean_track_unchanged_by_reject() -> None:
    track = _track(6, {i: (float(i), 0.0) for i in range(6)})
    out = reject_outliers(track, FPS, DIAG, CFG)
    np.testing.assert_array_equal(out.image_xy, track.image_xy)


def _cut_at(n: int, *frames: int) -> NDArray[np.bool_]:
    breaks = np.zeros(n, dtype=np.bool_)
    breaks[list(frames)] = True
    return breaks


def test_gap_across_scene_cut_stays_missing() -> None:
    track = _track(12, {0: (0.0, 0.0), 11: (110.0, 220.0)})
    out = interpolate_gaps(track, FPS, CFG, breaks=_cut_at(12, 6))
    assert np.isnan(out.image_xy[1:11]).all()
    assert np.isnan(out.pitch_xy[1:11]).all()
    assert not out.interpolated.any()


def test_cut_on_right_endpoint_blocks_fill() -> None:
    # breaks[11] puts the cut between frames 10 and 11, inside the span 0..11.
    track = _track(12, {0: (0.0, 0.0), 11: (110.0, 220.0)})
    out = interpolate_gaps(track, FPS, CFG, breaks=_cut_at(12, 11))
    assert not out.interpolated.any()


def test_same_gap_without_cut_is_filled() -> None:
    track = _track(12, {0: (0.0, 0.0), 11: (110.0, 220.0)})
    out = interpolate_gaps(track, FPS, CFG, breaks=np.zeros(12, dtype=np.bool_))
    assert out.interpolated[1:11].all()
    np.testing.assert_allclose(out.image_xy[5], [50.0, 100.0])


def test_cut_outside_gap_does_not_block_fill() -> None:
    # A cut on the left endpoint (between frames -1 and 0) is outside the span 0..11.
    track = _track(14, {0: (0.0, 0.0), 11: (110.0, 220.0), 13: (130.0, 260.0)})
    out = interpolate_gaps(track, FPS, CFG, breaks=_cut_at(14, 0, 13))
    assert out.interpolated[1:11].all()
    assert not out.interpolated[12]


def test_breaks_must_match_track_length() -> None:
    track = _track(5, {0: (0.0, 0.0), 4: (4.0, 4.0)})
    with pytest.raises(ValueError, match="breaks"):
        interpolate_gaps(track, FPS, CFG, breaks=np.zeros(4, dtype=np.bool_))
    with pytest.raises(ValueError, match="breaks"):
        reject_outliers(track, FPS, DIAG, CFG, breaks=np.zeros(6, dtype=np.bool_))


def _jump_track() -> BallTrack:
    # Five frames near the origin, then five frames 60 m away: a run of exactly
    # max_outlier_run_s (5 frames at 25 fps), so without a cut it is rejected as outliers.
    track = _track(10, {i: (float(i), 0.0) for i in range(10)})
    track.pitch_xy[5:] = [[60.0 + 0.1 * i, 0.0] for i in range(5)]
    return track


def test_jump_without_cut_is_rejected() -> None:
    out = reject_outliers(_jump_track(), FPS, DIAG, CFG)
    assert np.isnan(out.image_xy[5:]).all()
    assert np.isfinite(out.image_xy[:5]).all()


def test_jump_right_after_cut_is_not_rejected() -> None:
    out = reject_outliers(_jump_track(), FPS, DIAG, CFG, breaks=_cut_at(10, 5))
    assert np.isfinite(out.image_xy).all()
    assert np.isfinite(out.pitch_xy).all()


def test_cut_starts_a_fresh_walk_with_its_own_outlier_guard() -> None:
    # After the cut, the first sample is itself bad: the new walk drops it like a bad
    # first sample at the start of the track.
    track = _track(20, {i: (float(i), 0.0) for i in range(20)})
    track.pitch_xy[8:] = [[60.0 + 0.1 * i, 0.0] for i in range(12)]
    track.pitch_xy[8] = (0.0, 50.0)
    out = reject_outliers(track, FPS, DIAG, CFG, breaks=_cut_at(20, 8))
    assert np.isnan(out.image_xy[8]).all()
    assert np.isfinite(out.image_xy[:8]).all()
    assert np.isfinite(out.image_xy[9:]).all()


def test_shot_with_fewer_than_three_samples_is_kept() -> None:
    # Two inconsistent samples after the cut: impossible to tell which is wrong, so keep both.
    track = _track(8, {i: (float(i), 0.0) for i in range(8)})
    track.pitch_xy[6] = (60.0, 0.0)
    track.pitch_xy[7] = (0.0, 60.0)
    out = reject_outliers(track, FPS, DIAG, CFG, breaks=_cut_at(8, 6))
    assert np.isfinite(out.image_xy).all()


def test_track_rejects_inconsistent_shapes() -> None:
    with pytest.raises(ValueError, match="pitch_xy"):
        BallTrack(
            image_xy=np.zeros((3, 2)),
            pitch_xy=np.zeros((2, 2)),
            interpolated=np.zeros(3, dtype=np.bool_),
        )


coord = st.floats(-1e4, 1e4, allow_nan=False)


@given(
    a=st.tuples(coord, coord),
    b=st.tuples(coord, coord),
    gap=st.integers(1, 25),
)
def test_interpolated_points_lie_between_endpoints(
    a: tuple[float, float], b: tuple[float, float], gap: int
) -> None:
    n = gap + 2
    image: FloatArray = np.full((n, 2), np.nan)
    image[0], image[-1] = a, b
    track = BallTrack(
        image_xy=image, pitch_xy=image.copy(), interpolated=np.zeros(n, dtype=np.bool_)
    )
    out = interpolate_gaps(track, FPS, CFG)
    lo = np.minimum(a, b) - 1e-6
    hi = np.maximum(a, b) + 1e-6
    mid = out.image_xy[1:-1]
    assert out.interpolated[1:-1].all()
    assert ((mid >= lo) & (mid <= hi)).all()
