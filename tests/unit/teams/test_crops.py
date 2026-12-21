import numpy as np
import pytest

from futbol_eye.teams.crops import sample_crops_per_track, torso_crop


def _frame() -> np.ndarray:
    return np.arange(100 * 200 * 3, dtype=np.uint32).astype(np.uint8).reshape(100, 200, 3)


def test_torso_crop_is_upper_half_inset() -> None:
    box = np.array([40.0, 20.0, 80.0, 100.0])
    crop = torso_crop(_frame(), box, inset_fraction=0.25)
    # width 40 -> inset 10 each side; upper half height 40 -> inset 10 each side.
    assert crop.shape == (20, 20, 3)
    np.testing.assert_array_equal(crop, _frame()[30:50, 50:70])


def test_torso_crop_clipped_to_frame() -> None:
    box = np.array([-30.0, -20.0, 40.0, 60.0])
    crop = torso_crop(_frame(), box, inset_fraction=0.0)
    assert crop.shape[0] <= 100
    assert crop.shape[1] <= 200
    assert crop.shape == (20, 40, 3)  # rows -20..20 and cols -30..40 clipped


def test_torso_crop_outside_frame_is_empty() -> None:
    crop = torso_crop(_frame(), np.array([500.0, 500.0, 600.0, 700.0]), inset_fraction=0.2)
    assert crop.shape == (0, 0, 3)
    assert crop.dtype == np.uint8


def test_torso_crop_degenerate_box_is_empty() -> None:
    crop = torso_crop(_frame(), np.array([10.0, 10.0, 10.0, 10.0]), inset_fraction=0.2)
    assert crop.shape == (0, 0, 3)


@pytest.mark.parametrize("bad", [-0.1, 0.5, 0.9])
def test_torso_crop_validates_inset(bad: float) -> None:
    with pytest.raises(ValueError, match="inset_fraction"):
        torso_crop(_frame(), np.array([0.0, 0.0, 10.0, 10.0]), inset_fraction=bad)


def test_sample_crops_evenly_spaced() -> None:
    out = sample_crops_per_track({1: list(range(0, 100, 2))}, k=5, seed=0)
    assert out[1] == [0, 24, 48, 72, 98]


def test_sample_returns_all_when_few_frames() -> None:
    out = sample_crops_per_track({1: [3, 1, 2], 2: []}, k=5, seed=0)
    assert out == {1: [1, 2, 3], 2: []}


def test_sample_no_duplicates_and_deterministic() -> None:
    frames = {1: list(range(7)), 2: list(range(0, 1000, 3))}
    for k in (1, 2, 5, 6):
        a = sample_crops_per_track(frames, k=k, seed=1)
        assert a == sample_crops_per_track(frames, k=k, seed=9)
        for sel in a.values():
            assert len(sel) == len(set(sel))
            assert len(sel) <= k
            assert sel == sorted(sel)


def test_sample_rejects_non_positive_k() -> None:
    with pytest.raises(ValueError, match="k"):
        sample_crops_per_track({1: [1, 2]}, k=0, seed=0)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_torso_crop_non_finite_box_is_empty(bad: float) -> None:
    crop = torso_crop(_frame(), np.array([10.0, 10.0, bad, 50.0]), inset_fraction=0.2)
    assert crop.shape == (0, 0, 3)
    assert crop.dtype == np.uint8


def test_torso_crop_is_a_copy() -> None:
    frame = _frame()
    crop = torso_crop(frame, np.array([40.0, 20.0, 80.0, 100.0]), inset_fraction=0.0)
    crop[:] = 0
    assert frame[25:30, 45:50].any()
