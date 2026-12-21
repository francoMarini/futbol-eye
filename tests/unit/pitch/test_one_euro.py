import numpy as np
import pytest

from futbol_eye.domain.types import FloatArray
from futbol_eye.pitch.one_euro import OneEuroFilter

FPS = 25.0


def test_one_euro_reduces_jitter() -> None:
    rng = np.random.default_rng(0)
    noisy = 10.0 + rng.normal(0.0, 1.0, size=(300, 2))
    filt = OneEuroFilter(min_cutoff=1.0, beta=0.0, d_cutoff=1.0)
    out = np.array([filt(i / FPS, noisy[i]) for i in range(300)])
    assert out[50:].var() < 0.25 * noisy[50:].var()


def test_one_euro_follows_ramp() -> None:
    filt = OneEuroFilter(min_cutoff=1.0, beta=0.05, d_cutoff=1.0)
    slope = 20.0  # units per second
    out: FloatArray = np.zeros(2)
    for i in range(int(2 * FPS) + 1):
        t = i / FPS
        out = filt(t, np.array([slope * t, 0.0]))
        if i == int(FPS):
            lag_1s = slope * t - out[0]
    assert 0.0 <= lag_1s < 5.0
    assert slope * 2.0 - out[0] < 5.0


def test_first_sample_passes_through_and_reset_forgets() -> None:
    filt = OneEuroFilter(1.0, 0.05, 1.0)
    np.testing.assert_array_equal(filt(0.0, np.array([3.0, 4.0])), [3.0, 4.0])
    filt(0.04, np.array([5.0, 5.0]))
    filt.reset()
    np.testing.assert_array_equal(filt(10.0, np.array([100.0, 0.0])), [100.0, 0.0])


def test_non_increasing_time_returns_previous_output() -> None:
    filt = OneEuroFilter(1.0, 0.05, 1.0)
    first = filt(1.0, np.array([1.0]))
    again = filt(1.0, np.array([50.0]))
    np.testing.assert_array_equal(again, first)


def test_is_deterministic() -> None:
    xs = [np.array([float(i % 3), 1.0]) for i in range(20)]
    a, b = OneEuroFilter(1.0, 0.05, 1.0), OneEuroFilter(1.0, 0.05, 1.0)
    for i, x in enumerate(xs):
        np.testing.assert_array_equal(a(i / FPS, x), b(i / FPS, x))


def test_rejects_non_positive_cutoffs() -> None:
    with pytest.raises(ValueError, match="cutoff"):
        OneEuroFilter(0.0, 0.05, 1.0)
    with pytest.raises(ValueError, match="cutoff"):
        OneEuroFilter(1.0, 0.05, 0.0)


def test_rejects_negative_beta() -> None:
    with pytest.raises(ValueError, match="beta"):
        OneEuroFilter(1.0, -0.1, 1.0)
