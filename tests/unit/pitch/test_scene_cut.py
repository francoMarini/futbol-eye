import numpy as np
import pytest

from futbol_eye.pitch.scene_cut import is_scene_cut

THRESHOLD = 0.5


def _solid(value: int) -> np.ndarray:
    return np.full((48, 64, 3), value, dtype=np.uint8)


def test_scene_cut_identical_frames_false() -> None:
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 256, size=(48, 64, 3), dtype=np.uint8)
    assert not is_scene_cut(frame, frame.copy(), THRESHOLD)


def test_scene_cut_black_to_white_true() -> None:
    assert is_scene_cut(_solid(0), _solid(255), THRESHOLD)


def test_scene_cut_rejects_shape_mismatch_gracefully() -> None:
    small = np.zeros((10, 10, 3), dtype=np.uint8)
    assert is_scene_cut(small, _solid(255), THRESHOLD)


def test_scene_cut_rejects_bad_dtype() -> None:
    with pytest.raises(ValueError, match="uint8"):
        is_scene_cut(_solid(0).astype(np.float32), _solid(0), THRESHOLD)
