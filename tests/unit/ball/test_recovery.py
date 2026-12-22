import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from numpy.typing import NDArray

from futbol_eye.ball.recovery import BallTrack, interpolate_gaps
from futbol_eye.config import BallConfig
from futbol_eye.domain.types import FloatArray

CFG = BallConfig()
FPS = 25.0


def _track(n: int, present: dict[int, tuple[float, float]]) -> BallTrack:
    image = np.full((n, 2), np.nan)
    pitch = np.full((n, 2), np.nan)
    for i, (x, y) in present.items():
        image[i] = (x, y)
        pitch[i] = (x / 10.0, y / 10.0)
    return BallTrack(image_xy=image, pitch_xy=pitch, interpolated=np.zeros(n, dtype=np.bool_))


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
def test_empty_and_all_missing_inputs(n: int) -> None:
    out = interpolate_gaps(BallTrack.missing(n), FPS, CFG)
    assert out.image_xy.shape == (n, 2)
    assert np.isnan(out.image_xy).all()
    assert np.isnan(out.pitch_xy).all()
    assert not out.interpolated.any()


@pytest.mark.parametrize("fps", [0.0, -25.0, float("nan"), float("inf")])
def test_invalid_fps_raises(fps: float) -> None:
    track = _track(5, {0: (0.0, 0.0), 4: (1.0, 1.0)})
    with pytest.raises(ValueError, match="fps"):
        interpolate_gaps(track, fps, CFG)


def test_pitch_stays_nan_when_endpoint_has_no_pitch() -> None:
    track = _track(5, {0: (0.0, 0.0), 4: (4.0, 4.0)})
    track.pitch_xy[4] = np.nan
    out = interpolate_gaps(track, FPS, CFG)
    assert out.interpolated[1:4].all()
    assert np.isnan(out.pitch_xy[1:4]).all()
    np.testing.assert_allclose(out.image_xy[2], [2.0, 2.0])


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
