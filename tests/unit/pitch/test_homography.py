import cv2
import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from futbol_eye.config import PitchConfig
from futbol_eye.domain.types import FloatArray
from futbol_eye.pitch.homography import HomographyFit, fit_homography, project
from futbol_eye.pitch.model import PitchModel

PITCH = PitchModel()
CFG = PitchConfig()
# Known image -> pitch matrix (pixels to metres, with mild perspective).
H_TRUE: FloatArray = np.array(
    [[0.08, 0.01, -20.0], [0.005, 0.12, -15.0], [1e-5, 2e-4, 1.0]], dtype=np.float64
)


def _image_points() -> FloatArray:
    return project(np.linalg.inv(H_TRUE), PITCH.keypoints())


def _all_conf(n: int = 32, value: float = 0.9) -> FloatArray:
    return np.full(n, value, dtype=np.float64)


def test_recovers_known_homography() -> None:
    fit = fit_homography(_image_points(), _all_conf(), PITCH, CFG)
    assert fit is not None
    assert fit.n_inliers == 32
    assert fit.rms_error_m < 1e-6
    probe = np.array([[100.0, 100.0], [500.0, 300.0], [900.0, 600.0]])
    np.testing.assert_allclose(project(fit.matrix, probe), project(H_TRUE, probe), atol=1e-6)
    assert fit.is_reliable(CFG)


def test_returns_none_below_min_points() -> None:
    conf = np.zeros(32)
    conf[:3] = 0.9
    assert fit_homography(_image_points(), conf, PITCH, CFG) is None


def test_ignores_low_confidence_points() -> None:
    good = [0, 5, 13, 16, 24]  # not collinear
    conf = np.full(32, 0.4)
    conf[good] = 0.9
    img = _image_points()
    img[np.setdiff1d(np.arange(32), good)] += 500.0  # garbage, must be ignored
    fit = fit_homography(img, conf, PITCH, CFG)
    assert fit is not None
    assert fit.n_inliers == 5


def test_returns_none_for_collinear_points() -> None:
    idx = [0, 1, 2, 3, 4, 5]  # all on the left goal line
    conf = np.zeros(32)
    conf[idx] = 0.9
    assert fit_homography(_image_points(), conf, PITCH, CFG) is None


def _fit_subset(idx: list[int]) -> HomographyFit | None:
    conf = np.zeros(32)
    conf[idx] = 0.9
    return fit_homography(_image_points(), conf, PITCH, CFG)


def test_returns_none_for_three_collinear_plus_one() -> None:
    assert _fit_subset([0, 1, 2, 13]) is None


def test_returns_none_for_four_collinear_plus_one() -> None:
    assert _fit_subset([0, 1, 2, 3, 13]) is None


def test_well_spread_set_still_fits() -> None:
    fit = _fit_subset([0, 5, 13, 16, 24, 29, 30, 31])
    assert fit is not None
    assert fit.n_inliers == 8


def test_returns_none_when_inliers_are_degenerate(monkeypatch: pytest.MonkeyPatch) -> None:
    # RANSAC keeps only three collinear points plus one: inlier set is degenerate.
    mask = np.zeros((32, 1))
    mask[[0, 1, 2, 13]] = 1
    monkeypatch.setattr(cv2, "findHomography", lambda *a, **k: (H_TRUE, mask))
    assert fit_homography(_image_points(), _all_conf(), PITCH, CFG) is None


def test_duplicate_points_are_handled() -> None:
    img = _image_points()
    img[1] = img[0]
    assert fit_homography(img, _all_conf(), PITCH, CFG) is not None


def test_non_finite_keypoint_is_dropped() -> None:
    img = _image_points()
    img[3] = np.nan
    fit = fit_homography(img, _all_conf(), PITCH, CFG)
    assert fit is not None
    assert fit.n_inliers == 31


def test_returns_none_for_degenerate_determinant(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cv2, "findHomography", lambda *a, **k: (np.zeros((3, 3)), np.ones((32, 1))))
    assert fit_homography(_image_points(), _all_conf(), PITCH, CFG) is None


def test_returns_none_for_singular_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    singular = np.ones((3, 3))
    monkeypatch.setattr(cv2, "findHomography", lambda *a, **k: (singular, np.ones((32, 1))))
    assert fit_homography(_image_points(), _all_conf(), PITCH, CFG) is None


def test_returns_none_when_no_inliers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cv2, "findHomography", lambda *a, **k: (np.eye(3), np.zeros((32, 1))))
    assert fit_homography(_image_points(), _all_conf(), PITCH, CFG) is None


def test_returns_none_for_non_finite_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    bad = np.full((3, 3), np.nan)
    monkeypatch.setattr(cv2, "findHomography", lambda *a, **k: (bad, np.ones((32, 1))))
    assert fit_homography(_image_points(), _all_conf(), PITCH, CFG) is None


def test_returns_none_when_opencv_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cv2, "findHomography", lambda *a, **k: (None, None))
    assert fit_homography(_image_points(), _all_conf(), PITCH, CFG) is None


def test_rejects_mismatched_shapes() -> None:
    with pytest.raises(ValueError, match="shape"):
        fit_homography(_image_points()[:10], _all_conf(), PITCH, CFG)


def test_ransac_rejects_single_outlier() -> None:
    img = _image_points()
    img[7] += np.array([200.0, 0.0])
    fit = fit_homography(img, _all_conf(), PITCH, CFG)
    assert fit is not None
    assert fit.n_inliers == 31
    assert fit.rms_error_m < 0.1


def test_is_reliable_thresholds() -> None:
    m = np.eye(3)
    assert HomographyFit(m, 1.0, 10).is_reliable(CFG)
    assert not HomographyFit(m, CFG.max_rms_error_m + 0.1, 10).is_reliable(CFG)
    assert not HomographyFit(m, 0.1, CFG.min_inliers - 1).is_reliable(CFG)


def test_project_empty_and_bad_shape() -> None:
    assert project(np.eye(3), np.zeros((0, 2))).shape == (0, 2)
    with pytest.raises(ValueError, match="shape"):
        project(np.eye(3), np.zeros((4, 3)))
    with pytest.raises(ValueError, match="shape"):
        project(np.eye(2), np.zeros((4, 2)))


_coord = st.floats(-1000.0, 1000.0, allow_nan=False, allow_infinity=False)


@settings(deadline=None, max_examples=100)
@given(
    params=st.tuples(
        st.floats(-np.pi, np.pi),  # rotation
        st.floats(0.5, 2.0),  # scale
        st.floats(-100, 100),  # tx
        st.floats(-100, 100),  # ty
        st.floats(-1e-4, 1e-4),  # perspective x
        st.floats(-1e-4, 1e-4),  # perspective y
    ),
    pts=st.lists(st.tuples(_coord, _coord), min_size=1, max_size=20),
)
def test_project_round_trip(
    params: tuple[float, float, float, float, float, float],
    pts: list[tuple[float, float]],
) -> None:
    angle, scale, tx, ty, px, py = params
    c, s = np.cos(angle), np.sin(angle)
    h = np.array([[scale * c, -scale * s, tx], [scale * s, scale * c, ty], [px, py, 1.0]])
    p = np.array(pts, dtype=np.float64)
    # Keep every point well in front of the plane at infinity.
    assume(bool(np.all(np.abs(h[2, 0] * p[:, 0] + h[2, 1] * p[:, 1]) < 0.3)))
    back = project(np.linalg.inv(h), project(h, p))
    np.testing.assert_allclose(back, p, atol=1e-6, rtol=1e-6)
