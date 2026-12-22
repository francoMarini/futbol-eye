import numpy as np
import pytest

from futbol_eye.config import PitchConfig
from futbol_eye.domain.types import FloatArray, HomographyStatus
from futbol_eye.pitch.homography import HomographyFit, fit_homography, project
from futbol_eye.pitch.model import PitchModel
from futbol_eye.pitch.tracker import HomographyTracker

CFG = PitchConfig()
FPS = 25.0
SIZE = (1280, 720)
H_TRUE: FloatArray = np.array(
    [[0.08, 0.01, -20.0], [0.005, 0.12, -15.0], [1e-5, 2e-4, 1.0]], dtype=np.float64
)
CORNERS: FloatArray = np.array([[0, 0], [1280, 0], [1280, 720], [0, 720]], dtype=np.float64)


def _good(matrix: FloatArray = H_TRUE) -> HomographyFit:
    return HomographyFit(matrix=matrix, rms_error_m=0.1, n_inliers=20, n_points=20)


def _bad() -> HomographyFit:
    return HomographyFit(matrix=H_TRUE, rms_error_m=50.0, n_inliers=20, n_points=20)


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


def test_sequence_of_four_point_fits_ends_lost() -> None:
    pitch = PitchModel()
    image = project(np.linalg.inv(H_TRUE), pitch.keypoints())
    conf = np.zeros(len(image))
    conf[[0, 5, 24, 29]] = 0.9
    fit = fit_homography(image, conf, pitch, CFG)
    assert fit is not None
    tr = _tracker()
    tr.update(0.0, _good(), scene_cut=False)
    n_frames = int(CFG.hold_s * FPS) + 1
    statuses = [tr.update(k / FPS, fit, scene_cut=False).status for k in range(1, n_frames + 1)]
    assert HomographyStatus.RELIABLE not in statuses
    assert statuses[-1] is HomographyStatus.LOST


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


# Horizon in the frame: w = y / 360 - 0.5 is negative above row 180, so the top corners
# project behind the camera (finite but mirrored). w at bottom-centre is 1.5.
H_HORIZON: FloatArray = np.array(
    [[0.05, 0.0, -32.0], [0.0, 0.1, -10.0], [0.0, 1.0 / 360.0, -0.5]], dtype=np.float64
)


def _w(matrix: FloatArray, points: FloatArray) -> FloatArray:
    return np.asarray(points @ matrix[2, :2] + matrix[2, 2], dtype=np.float64)


def _self_intersects(poly: FloatArray) -> bool:
    """True when two non-adjacent edges of the quad cross."""

    def cross(o: FloatArray, a: FloatArray, b: FloatArray) -> float:
        return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))

    def crosses(p1: FloatArray, p2: FloatArray, q1: FloatArray, q2: FloatArray) -> bool:
        return (cross(p1, p2, q1) * cross(p1, p2, q2) < 0) and (
            cross(q1, q2, p1) * cross(q1, q2, p2) < 0
        )

    return crosses(poly[0], poly[1], poly[2], poly[3]) or crosses(
        poly[1], poly[2], poly[3], poly[0]
    )


def test_horizon_in_frame_gives_visible_ground_quad() -> None:
    assert (_w(H_HORIZON, CORNERS[:2]) < 0).all()  # the raw corner polygon would be mirrored
    out = _tracker().update(0.0, _good(H_HORIZON), scene_cut=False)
    assert out.status is HomographyStatus.RELIABLE
    assert out.matrix is not None
    assert out.camera_polygon_m is not None
    poly = out.camera_polygon_m
    assert poly.shape == (4, 2)
    assert np.all(np.isfinite(poly))
    assert not _self_intersects(poly)
    # Round trip: the polygon maps back to the image quad whose top edge moved down to y*.
    w_bottom = _w(H_HORIZON, np.array([[SIZE[0] / 2, SIZE[1]]]))[0]
    y_star = (CFG.horizon_margin_rel * w_bottom + 0.5) * 360.0
    quad = np.array(
        [[0, y_star], [SIZE[0], y_star], [SIZE[0], SIZE[1]], [0, SIZE[1]]], dtype=np.float64
    )
    np.testing.assert_allclose(project(np.linalg.inv(out.matrix), poly), quad, atol=1e-6)
    np.testing.assert_allclose(project(out.matrix, quad), poly, atol=1e-9)
    # Every vertex is in front of the camera, with at least the configured margin.
    w = _w(out.matrix, quad)
    w_bc = _w(out.matrix, np.array([[SIZE[0] / 2, SIZE[1]]]))[0]
    assert (w >= CFG.horizon_margin_rel * w_bc - 1e-12).all()
    assert (w > 0).all()


def test_horizon_fit_is_raw_and_resets_the_filter() -> None:
    tr = _tracker()
    tr.update(0.0, _good(), scene_cut=False)
    horizon = tr.update(0.04, _good(H_HORIZON), scene_cut=False)
    assert horizon.matrix is not None
    np.testing.assert_allclose(horizon.matrix, H_HORIZON)
    # The filter was reset: the next normal fit passes through unblended.
    out = tr.update(0.08, _good(), scene_cut=False)
    np.testing.assert_allclose(out.camera_polygon_m, project(H_TRUE, CORNERS), atol=1e-9)


def test_homography_sign_does_not_change_the_result() -> None:
    for matrix in (H_TRUE, H_HORIZON):
        pos = _tracker().update(0.0, _good(matrix), scene_cut=False)
        neg = _tracker().update(0.0, _good(-matrix), scene_cut=False)
        assert pos.status is neg.status is HomographyStatus.RELIABLE
        assert pos.matrix is not None
        assert neg.matrix is not None
        np.testing.assert_allclose(neg.camera_polygon_m, pos.camera_polygon_m, atol=1e-6)
        scale = pos.matrix[2, 2] / neg.matrix[2, 2]
        np.testing.assert_allclose(neg.matrix * scale, pos.matrix, atol=1e-9)
        assert _w(neg.matrix, np.array([[SIZE[0] / 2, SIZE[1]]]))[0] > 0


@pytest.mark.parametrize("h33", [1.0, 1.0 + 1e-6, 1.0 - 1e-6])
def test_bottom_centre_on_horizon_is_not_reliable(h33: float) -> None:
    # w = h33 - y / 720 is (about) zero at the bottom row.
    m: FloatArray = np.array([[0.05, 0.0, -32.0], [0.0, 0.1, -10.0], [0.0, -1.0 / 720.0, h33]])
    with np.errstate(all="raise"):
        assert _tracker().update(0.0, _good(m), scene_cut=False).status is HomographyStatus.LOST
    tr = _tracker()
    tr.update(0.0, _good(), scene_cut=False)
    assert tr.update(0.04, _good(m), scene_cut=False).status is HomographyStatus.HELD


@pytest.mark.parametrize(
    "third_row",
    [
        # w = x / 500: the whole left edge is on the horizon, so no row y* < height clears it.
        (2e-3, 0.0, 0.0),
        # The horizon crosses the frame near the bottom: w at bottom-centre is below the margin.
        (1e-3, 1e-3, -1.4),
    ],
)
def test_no_visible_ground_quad_is_not_reliable(third_row: tuple[float, float, float]) -> None:
    m: FloatArray = np.array([[0.05, 0.0, -32.0], [0.0, 0.1, -10.0], third_row])
    with np.errstate(all="raise"):
        out = _tracker().update(0.0, _good(m), scene_cut=False)
    assert out.status is HomographyStatus.LOST


def test_rejects_bad_constructor_args() -> None:
    with pytest.raises(ValueError, match="fps"):
        HomographyTracker(CFG, SIZE, 0.0)
    with pytest.raises(ValueError, match="frame_size"):
        HomographyTracker(CFG, (0, 720), FPS)
