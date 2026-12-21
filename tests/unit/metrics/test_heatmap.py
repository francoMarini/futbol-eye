import numpy as np
import pytest

from futbol_eye.config import MetricsConfig
from futbol_eye.metrics.heatmap import team_heatmap
from futbol_eye.pitch.model import PitchModel

CFG = MetricsConfig()
PITCH = PitchModel()


def test_heatmap_peak_at_dense_region() -> None:
    pts = np.array([[80.0, 20.0]] * 30 + [[10.0, 50.0]] * 3)
    h = team_heatmap(pts, PITCH, CFG)
    bins_x, bins_y = CFG.heatmap_bins
    assert h.shape == (bins_y, bins_x)
    assert h.max() == 1.0
    iy, ix = np.unravel_index(int(np.argmax(h)), h.shape)
    assert ix == int(80.0 / PITCH.length_m * bins_x)
    assert iy == int(20.0 / PITCH.width_m * bins_y)


def test_heatmap_empty_is_zeros() -> None:
    bins_x, bins_y = CFG.heatmap_bins
    for pts in (np.empty((0, 2)), np.array([[-5.0, 3.0], [np.nan, 1.0], [200.0, 10.0]])):
        h = team_heatmap(pts, PITCH, CFG)
        assert h.shape == (bins_y, bins_x)
        assert not h.any()
        assert np.isfinite(h).all()


def test_heatmap_does_not_wrap_at_edges() -> None:
    h = team_heatmap(np.array([[0.1, 0.1]] * 5), PITCH, CFG)
    assert h[-1, -1] == 0.0
    assert h[0, -1] == 0.0


@pytest.mark.parametrize("shape", [(4,), (3, 3), (2, 2, 2), (5, 1)])
def test_heatmap_rejects_points_that_are_not_n_by_2(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"points_m must have shape \(N, 2\)"):
        team_heatmap(np.zeros(shape), PITCH, CFG)


def test_heatmap_accepts_flat_empty_input() -> None:
    assert not team_heatmap(np.zeros(0), PITCH, CFG).any()
