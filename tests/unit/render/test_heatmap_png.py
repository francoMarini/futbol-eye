from pathlib import Path

import cv2
import numpy as np
import pytest

from futbol_eye.pitch.model import PitchModel
from futbol_eye.render.heatmap_png import write_heatmap_png


def _blob() -> np.ndarray:
    h = np.zeros((34, 52))
    h[15:19, 24:28] = 1.0
    return h


def test_heatmap_png_written(tmp_path: Path) -> None:
    out = tmp_path / "heat.png"
    write_heatmap_png({0: _blob(), 1: _blob() * 0.5}, PitchModel(), out)
    img = cv2.imread(str(out))
    assert img is not None
    assert img.shape[0] == (68 * 8)
    assert img.shape[1] > 2 * (105 * 8)


def test_all_zero_team_still_gets_a_panel(tmp_path: Path) -> None:
    both = tmp_path / "both.png"
    one = tmp_path / "one.png"
    write_heatmap_png({0: _blob(), 1: np.zeros((34, 52))}, PitchModel(), both)
    write_heatmap_png({0: _blob()}, PitchModel(), one)
    a, b = cv2.imread(str(both)), cv2.imread(str(one))
    assert a.shape[1] > b.shape[1]
    # The empty panel holds only pitch colour and lines: no heat colours.
    panel1 = a[:, b.shape[1] + 12 :]
    assert panel1.shape == b.shape

    def heat_pixels(img: np.ndarray) -> int:
        # JET colours are saturated blue/cyan/red; pitch and line colours are not.
        mx, mn = img.max(axis=2).astype(int), img.min(axis=2).astype(int)
        return int(((mx - mn) > 150).sum())

    assert heat_pixels(b) > 0
    assert heat_pixels(panel1) == 0


def test_nan_heatmap_does_not_crash(tmp_path: Path) -> None:
    write_heatmap_png({0: np.full((34, 52), np.nan)}, PitchModel(), tmp_path / "n.png")
    assert (tmp_path / "n.png").exists()


def test_empty_mapping_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least one team"):
        write_heatmap_png({}, PitchModel(), tmp_path / "x.png")


def test_unwritable_path_raises(tmp_path: Path) -> None:
    with pytest.raises(OSError, match="could not write"):
        write_heatmap_png({0: _blob()}, PitchModel(), tmp_path / "missing" / "x.png")
