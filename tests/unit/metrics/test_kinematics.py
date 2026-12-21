import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from futbol_eye.config import MetricsConfig
from futbol_eye.domain.types import FloatArray
from futbol_eye.metrics.kinematics import TrackSeries, distance_m, smooth_positions, speeds_kmh

CFG = MetricsConfig()
FPS = 25.0


def _series(
    xy: FloatArray,
    frames: np.ndarray | None = None,
    reliable: np.ndarray | None = None,
    edge: np.ndarray | None = None,
) -> TrackSeries:
    n = len(xy)
    return TrackSeries(
        frames=np.arange(n, dtype=np.int64) if frames is None else frames.astype(np.int64),
        pitch_xy=xy,
        reliable=np.ones(n, dtype=bool) if reliable is None else reliable,
        touches_edge=np.zeros(n, dtype=bool) if edge is None else edge,
    )


def _line(speed_ms: float, seconds: float = 3.0) -> FloatArray:
    n = int(seconds * FPS)
    x = 10.0 + speed_ms * np.arange(n) / FPS
    return np.column_stack([x, np.full(n, 30.0)])


def test_constant_velocity_speed() -> None:
    v = speeds_kmh(_series(_line(5.0)), FPS, CFG)
    shown = v[np.isfinite(v)]
    assert len(shown) > 0
    assert np.all(np.abs(shown - 18.0) <= 0.5)


def test_speed_hidden_during_first_second() -> None:
    v = speeds_kmh(_series(_line(5.0)), FPS, CFG)
    assert np.all(np.isnan(v[: int(CFG.min_track_age_s * FPS)]))
    assert np.isfinite(v[-14])


def test_speed_hidden_when_window_unreliable() -> None:
    xy = _line(5.0, 4.0)
    rel = np.ones(len(xy), dtype=bool)
    rel[60] = False
    v = speeds_kmh(_series(xy, reliable=rel), FPS, CFG)
    half = int(CFG.speed_window_s * FPS) // 2
    assert np.all(np.isnan(v[60 - half : 60 + half + 1]))
    assert np.isfinite(v[-14])
    assert np.isfinite(v[30])


def test_speed_hidden_when_touching_edge() -> None:
    xy = _line(5.0, 4.0)
    edge = np.zeros(len(xy), dtype=bool)
    edge[70] = True
    v = speeds_kmh(_series(xy, edge=edge), FPS, CFG)
    assert np.isnan(v[70])
    assert np.isfinite(v[-14])


def test_speed_hidden_above_38_kmh() -> None:
    v = speeds_kmh(_series(_line(12.0)), FPS, CFG)
    assert np.all(np.isnan(v))


def test_speed_is_not_bridged_over_frame_gaps() -> None:
    xy = _line(5.0, 4.0)
    keep = np.ones(len(xy), dtype=bool)
    keep[60:64] = False
    frames = np.arange(len(xy))[keep]
    v = speeds_kmh(_series(xy[keep], frames=frames), FPS, CFG)
    assert np.isnan(v[np.searchsorted(frames, 59)])
    assert np.isnan(v[np.searchsorted(frames, 64)])


def test_distance_straight_line() -> None:
    xy = np.column_stack([np.linspace(0.0, 10.0, 51), np.zeros(51)])
    assert distance_m(_series(xy), FPS, CFG) == pytest.approx(10.0, abs=0.2)


def test_distance_ignores_unreliable_segments() -> None:
    xy = np.column_stack([np.linspace(0.0, 10.0, 51), np.zeros(51)])
    xy[20:30, 0] = np.nan
    rel = np.ones(51, dtype=bool)
    rel[20:30] = False
    d = distance_m(_series(xy, reliable=rel), FPS, CFG)
    expected = 0.2 * 19 + 0.2 * 20
    assert d == pytest.approx(expected, abs=1e-9)


def test_distance_does_not_bridge_frame_gaps() -> None:
    xy = np.array([[0.0, 0.0], [0.2, 0.0], [5.0, 0.0], [5.2, 0.0]])
    d = distance_m(_series(xy, frames=np.array([0, 1, 10, 11])), FPS, CFG)
    assert d == pytest.approx(0.4)


def test_distance_skips_implausible_jumps() -> None:
    xy = np.array([[0.0, 0.0], [0.2, 0.0], [30.0, 0.0], [30.2, 0.0]])
    assert distance_m(_series(xy), FPS, CFG) == pytest.approx(0.4)


def test_smooth_positions_does_not_leak_across_nan() -> None:
    xy = np.column_stack(
        [np.r_[np.zeros(10), np.nan, np.full(10, 100.0)], np.r_[np.zeros(10), np.nan, np.zeros(10)]]
    )
    out = smooth_positions(xy, FPS, 0.2)
    assert np.isnan(out[10]).all()
    assert np.all(out[:10, 0] == 0.0)
    assert np.all(out[11:, 0] == 100.0)


def test_empty_series() -> None:
    s = _series(np.zeros((0, 2)))
    assert speeds_kmh(s, FPS, CFG).shape == (0,)
    assert distance_m(s, FPS, CFG) == 0.0


@pytest.mark.parametrize("fps", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_fps_raises(fps: float) -> None:
    s = _series(_line(1.0))
    with pytest.raises(ValueError, match="fps"):
        speeds_kmh(s, fps, CFG)
    with pytest.raises(ValueError, match="fps"):
        distance_m(s, fps, CFG)
    with pytest.raises(ValueError, match="fps"):
        smooth_positions(s.pitch_xy, fps, 1.0)


def test_series_validates_shapes() -> None:
    with pytest.raises(ValueError, match="pitch_xy"):
        TrackSeries(
            frames=np.arange(3),
            pitch_xy=np.zeros((2, 2)),
            reliable=np.ones(3, dtype=bool),
            touches_edge=np.zeros(3, dtype=bool),
        )
    with pytest.raises(ValueError, match="increasing"):
        _series(np.zeros((3, 2)), frames=np.array([0, 2, 1]))


_steps = st.lists(
    st.tuples(
        st.floats(-1.0, 1.0),
        st.floats(-1.0, 1.0),
        st.booleans(),
    ),
    min_size=2,
    max_size=60,
)


@given(steps=_steps)
def test_distance_non_negative_and_monotonic_in_prefix(
    steps: list[tuple[float, float, bool]],
) -> None:
    xy = np.cumsum(np.array([[s[0], s[1]] for s in steps]), axis=0)
    rel = np.array([s[2] for s in steps])
    series = _series(xy, reliable=rel)
    prev = 0.0
    for k in range(len(steps) + 1):
        prefix = _series(xy[:k], reliable=rel[:k])
        d = distance_m(prefix, FPS, CFG)
        assert d >= 0.0
        assert d >= prev - 1e-12
        prev = d
    assert distance_m(series, FPS, CFG) == pytest.approx(prev)
