import numpy as np
import pytest

from futbol_eye.teams.pca_reducer import PcaReducer


def test_reduces_to_requested_components() -> None:
    x = np.random.default_rng(0).normal(size=(20, 6))
    assert PcaReducer(3, seed=0).fit_transform(x).shape == (20, 3)


def test_components_clamped_for_small_input() -> None:
    x = np.random.default_rng(0).normal(size=(2, 6))
    reducer = PcaReducer(5, seed=0)
    assert reducer.fit_transform(x).shape == (2, 2)
    assert reducer.transform(x).shape == (2, 2)


def test_single_sample() -> None:
    out = PcaReducer(3, seed=0).fit_transform(np.ones((1, 4)))
    assert out.shape == (1, 1)


def test_transform_before_fit_raises() -> None:
    with pytest.raises(RuntimeError, match="fit_transform"):
        PcaReducer(2, seed=0).transform(np.zeros((3, 4)))


def test_rejects_invalid_components() -> None:
    with pytest.raises(ValueError, match="n_components"):
        PcaReducer(0, seed=0)


def test_deterministic() -> None:
    x = np.random.default_rng(1).normal(size=(30, 8))
    a = PcaReducer(3, seed=2).fit_transform(x)
    b = PcaReducer(3, seed=2).fit_transform(x)
    np.testing.assert_array_equal(a, b)
