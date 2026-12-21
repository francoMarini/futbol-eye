import math

import pytest

from futbol_eye.domain.timing import KMH_PER_MS, RoundingMode, check_fps, frames_for


def test_kmh_per_ms() -> None:
    assert pytest.approx(36.0) == 10.0 * KMH_PER_MS


@pytest.mark.parametrize("fps", [0.0, -1.0, math.nan, math.inf])
def test_check_fps_rejects_bad_values(fps: float) -> None:
    with pytest.raises(ValueError, match="fps"):
        check_fps(fps)


@pytest.mark.parametrize(
    ("seconds", "fps", "mode", "expected"),
    [
        # Exact products: every mode gives the same count.
        (0.5, 20.0, "floor", 10),
        (0.5, 20.0, "ceil", 10),
        (0.5, 20.0, "round", 10),
        # Fractional products.
        (0.5, 25.0, "floor", 12),
        (0.5, 25.0, "ceil", 13),
        (0.5, 25.0, "round", 13),  # 12.5 rounds half up
        (0.3, 25.0, "round", 8),  # 7.5 rounds half up
        (0.2, 29.97, "round", 6),  # 5.994
        (0.0, 25.0, "floor", 0),
        (0.0, 25.0, "ceil", 0),
        (0.0, 25.0, "round", 0),
    ],
)
def test_frames_for_modes(seconds: float, fps: float, mode: RoundingMode, expected: int) -> None:
    assert frames_for(seconds, fps, mode=mode) == expected


def test_frames_for_absorbs_float_error_at_whole_frames() -> None:
    # 2.2 * 25 = 55.00000000000001 and 0.58 * 50 = 28.999999999999996 in binary floating point.
    assert 2.2 * 25.0 > 55.0
    assert 0.58 * 50.0 < 29.0
    assert frames_for(2.2, 25.0, mode="ceil") == 55
    assert frames_for(0.58, 50.0, mode="floor") == 29
    assert frames_for(1.0, 29.97, mode="floor") == 29
    assert frames_for(1.0, 29.97, mode="ceil") == 30


@pytest.mark.parametrize("fps", [0.0, math.nan])
def test_frames_for_validates_fps(fps: float) -> None:
    with pytest.raises(ValueError, match="fps"):
        frames_for(1.0, fps, mode="floor")


@pytest.mark.parametrize("seconds", [-0.1, math.nan, math.inf])
def test_frames_for_validates_seconds(seconds: float) -> None:
    with pytest.raises(ValueError, match="seconds"):
        frames_for(seconds, 25.0, mode="floor")


def test_frames_for_rejects_unknown_mode() -> None:
    with pytest.raises(ValueError, match="mode"):
        frames_for(1.0, 25.0, mode="trunc")  # type: ignore[arg-type]
