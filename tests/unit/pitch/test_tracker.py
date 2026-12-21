import numpy as np
import pytest

from futbol_eye.config import PitchConfig
from futbol_eye.domain.types import FloatArray, HomographyStatus
from futbol_eye.pitch.homography import HomographyFit, project
from futbol_eye.pitch.tracker import HomographyTracker

CFG = PitchConfig()
FPS = 25.0
SIZE = (1280, 720)
H_TRUE: FloatArray = np.array(
    [[0.08, 0.01, -20.0], [0.005, 0.12, -15.0], [1e-5, 2e-4, 1.0]], dtype=np.float64
)
CORNERS: FloatArray = np.array([[0, 0], [1280, 0], [1280, 720], [0, 720]], dtype=np.float64)


def _good(matrix: FloatArray = H_TRUE) -> HomographyFit:
    return HomographyFit(matrix=matrix, rms_error_m=0.1, n_inliers=20)


def _bad() -> HomographyFit:
    return HomographyFit(matrix=H_TRUE, rms_error_m=50.0, n_inliers=20)


def _tracker() -> HomographyTracker:
    return HomographyTracker(CFG, SIZE, FPS)


def test_reliable_fit_gives_reliable_status() -> None:
    out = _tracker().update(0.0, _good(), scene_cut=False)
    assert out.status is HomographyStatus.RELIABLE
    assert out.matrix is not None
    assert out.camera_polygon_m is not None
    assert out.camera_polygon_m.shape == (4, 2)
    assert out.rms_error_m == pytest.approx(0.1)


def test_unreliable_fit_is_held_for_hold_s() -> None:
    tr = _tracker()
    tr.update(0.0, _good(), scene_cut=False)
    statuses = [tr.update(k / FPS, _bad(), scene_cut=False).status for k in range(1, 14)]
    assert statuses[:12] == [HomographyStatus.HELD] * 12
    assert statuses[12] is HomographyStatus.LOST


def test_hold_boundary_exactly_at_limit_is_held() -> None:
    # 0.5 s * 20 fps = 10 frames exactly: frame 10 is held, frame 11 is lost.
    tr = HomographyTracker(CFG, SIZE, 20.0)
    tr.update(0.0, _good(), scene_cut=False)
    statuses = [tr.update(k / 20.0, None, scene_cut=False).status for k in range(1, 12)]
    assert statuses[9] is HomographyStatus.HELD
    assert statuses[10] is HomographyStatus.LOST


def test_held_keeps_last_matrix_and_polygon() -> None:
    tr = _tracker()
    good = tr.update(0.0, _good(), scene_cut=False)
    held = tr.update(0.04, None, scene_cut=False)
    assert held.status is HomographyStatus.HELD
    np.testing.assert_array_equal(held.matrix, good.matrix)
    np.testing.assert_array_equal(held.camera_polygon_m, good.camera_polygon_m)


def test_lost_has_no_matrix() -> None:
    out = _tracker().update(0.0, None, scene_cut=False)
    assert out.status is HomographyStatus.LOST
    assert out.matrix is None
    assert out.camera_polygon_m is None
    assert out.rms_error_m is None


def test_recovers_after_lost() -> None:
    tr = _tracker()
    tr.update(-1 / FPS, _good(), scene_cut=False)
    for k in range(20):
        tr.update(k / FPS, None, scene_cut=False)
    other: FloatArray = np.array([[0.2, 0.0, 5.0], [0.0, 0.2, 5.0], [0.0, 0.0, 1.0]])
    out = tr.update(20 / FPS, _good(other), scene_cut=False)
    assert out.status is HomographyStatus.RELIABLE
    assert out.camera_polygon_m is not None
    np.testing.assert_allclose(out.camera_polygon_m, project(other, CORNERS), atol=1e-9)


def test_scene_cut_resets_hold_and_filter() -> None:
    tr = _tracker()
    tr.update(0.0, _good(), scene_cut=False)
    assert tr.update(0.04, None, scene_cut=True).status is HomographyStatus.LOST
    # The next reliable fit is not blended with the pre-cut state.
    other: FloatArray = np.array([[0.2, 0.0, 5.0], [0.0, 0.2, 5.0], [0.0, 0.0, 1.0]])
    out = tr.update(0.08, _good(other), scene_cut=False)
    assert out.camera_polygon_m is not None
    np.testing.assert_allclose(out.camera_polygon_m, project(other, CORNERS), atol=1e-9)


def test_scene_cut_with_good_fit_is_reliable_and_unblended() -> None:
    tr = _tracker()
    tr.update(0.0, _good(), scene_cut=False)
    other: FloatArray = np.array([[0.2, 0.0, 5.0], [0.0, 0.2, 5.0], [0.0, 0.0, 1.0]])
    out = tr.update(0.04, _good(other), scene_cut=True)
    assert out.status is HomographyStatus.RELIABLE
    np.testing.assert_allclose(out.camera_polygon_m, project(other, CORNERS), atol=1e-9)


def test_smoothed_matrix_maps_corners_to_polygon() -> None:
    tr = _tracker()
    rng = np.random.default_rng(1)
    out = tr.update(0.0, _good(), scene_cut=False)
    for k in range(1, 10):
        jitter = H_TRUE.copy()
        jitter[0, 2] += rng.normal(0.0, 0.05)
        out = tr.update(k / FPS, _good(jitter), scene_cut=False)
    assert out.matrix is not None
    assert out.camera_polygon_m is not None
    np.testing.assert_allclose(project(out.matrix, CORNERS), out.camera_polygon_m, atol=1e-6)


def test_horizon_corner_is_treated_as_unreliable() -> None:
    # Third row makes the w of the image corner (1280, 720) exactly zero.
    m: FloatArray = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1 / 1280, 0.0, 1.0]])
    m[2, 1] = 0.0
    m[2, 0] = -1.0 / 1280.0
    # corner (1280, *) -> w = 1 - 1 = 0
    tr = _tracker()
    with np.errstate(all="raise"):
        out = tr.update(0.0, _good(m), scene_cut=False)
    assert out.status is HomographyStatus.LOST


def test_horizon_fit_after_good_state_is_held_not_propagated() -> None:
    tr = _tracker()
    tr.update(0.0, _good(), scene_cut=False)
    m: FloatArray = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0 / 1280.0, 0.0, 1.0]])
    out = tr.update(0.04, _good(m), scene_cut=False)
    assert out.status is HomographyStatus.HELD
    assert out.matrix is not None
    assert np.all(np.isfinite(out.matrix))


def test_rejects_bad_constructor_args() -> None:
    with pytest.raises(ValueError, match="fps"):
        HomographyTracker(CFG, SIZE, 0.0)
    with pytest.raises(ValueError, match="frame_size"):
        HomographyTracker(CFG, (0, 720), FPS)
