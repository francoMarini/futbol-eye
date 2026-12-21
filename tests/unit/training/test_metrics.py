import math
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from futbol_eye.config import PitchConfig
from futbol_eye.domain.types import FloatArray
from futbol_eye.pitch.model import NUM_KEYPOINTS, PitchModel
from futbol_eye.training.metrics import (
    ClassMetrics,
    DetectionMetrics,
    PitchMetrics,
    build_detection_metrics,
    homography_error_on_split,
    per_keypoint_error_m,
    read_metrics_json,
    write_metrics_json,
)

PITCH = PitchModel()
CFG = PitchConfig()
PX_PER_M = 10.0
ORIGIN_PX = np.array([50.0, 40.0])
WORLD = PITCH.keypoints()


def _image_points() -> FloatArray:
    return WORLD * PX_PER_M + ORIGIN_PX


def _frame(
    offset_px: tuple[float, float] = (0.0, 0.0), conf: float = 0.9
) -> tuple[FloatArray, FloatArray, FloatArray, np.ndarray]:
    pred = _image_points()
    gt = pred + np.asarray(offset_px)
    return pred, np.full(NUM_KEYPOINTS, conf), gt, np.ones(NUM_KEYPOINTS, dtype=bool)


def _split(frames: list[tuple]) -> tuple:  # type: ignore[type-arg]
    return tuple(list(col) for col in zip(*frames, strict=True))


def test_perfect_predictions_zero_error() -> None:
    pred, conf, gt, vis = _split([_frame(), _frame()])
    error, share = homography_error_on_split(pred, conf, gt, vis, PITCH, CFG)
    assert error == pytest.approx(0.0, abs=1e-6)
    assert share == 1.0


def test_known_offset_gives_expected_error() -> None:
    pred, conf, gt, vis = _split([_frame((10.0, 0.0))])
    error, _ = homography_error_on_split(pred, conf, gt, vis, PITCH, CFG)
    assert error == pytest.approx(1.0, abs=1e-6)  # 10 px at 10 px/m


def test_frames_without_fit_counted() -> None:
    pred, conf, gt, vis = _split([_frame(), _frame(conf=0.0)])
    error, share = homography_error_on_split(pred, conf, gt, vis, PITCH, CFG)
    assert share == 0.5
    assert error == pytest.approx(0.0, abs=1e-6)


def test_no_fitted_frame_gives_nan_error() -> None:
    pred, conf, gt, vis = _split([_frame(conf=0.0)])
    error, share = homography_error_on_split(pred, conf, gt, vis, PITCH, CFG)
    assert math.isnan(error)
    assert share == 0.0


def test_unreliable_fit_counts_as_no_homography() -> None:
    strict = PitchConfig(max_rms_error_m=1e-6)
    rng = np.random.default_rng(0)
    pred, conf, gt, vis = _frame()
    noisy = pred + rng.normal(0.0, 1.0, pred.shape)
    error, share = homography_error_on_split([noisy], [conf], [gt], [vis], PITCH, strict)
    assert share == 0.0
    assert math.isnan(error)


def test_only_visible_keypoints_are_scored() -> None:
    pred, conf, gt, vis = _frame()
    gt = gt.copy()
    gt[0] += (1000.0, 1000.0)  # wrong but invisible
    vis = vis.copy()
    vis[0] = False
    error, _ = homography_error_on_split([pred], [conf], [gt], [vis], PITCH, CFG)
    assert error == pytest.approx(0.0, abs=1e-6)


def test_empty_split_gives_nan_and_zero_share() -> None:
    error, share = homography_error_on_split([], [], [], [], PITCH, CFG)
    assert math.isnan(error)
    assert share == 0.0


def test_mismatched_lengths_raise() -> None:
    pred, conf, gt, vis = _frame()
    with pytest.raises(ValueError, match="same number"):
        homography_error_on_split([pred], [conf, conf], [gt], [vis], PITCH, CFG)


def test_bad_shapes_raise() -> None:
    pred, conf, gt, vis = _frame()
    with pytest.raises(ValueError, match="shape"):
        homography_error_on_split([pred[:5]], [conf], [gt], [vis], PITCH, CFG)
    with pytest.raises(ValueError, match="shape"):
        homography_error_on_split([pred], [conf[:5]], [gt], [vis], PITCH, CFG)
    with pytest.raises(ValueError, match="shape"):
        homography_error_on_split([pred], [conf], [gt[:5]], [vis], PITCH, CFG)
    with pytest.raises(ValueError, match="shape"):
        homography_error_on_split([pred], [conf], [gt], [vis[:5]], PITCH, CFG)


def test_per_keypoint_error_is_nan_mean_per_index() -> None:
    pred, conf, gt, vis = _frame()
    gt = gt.copy()
    gt[11] += (20.0, 0.0)  # 2 m off
    vis = vis.copy()
    vis[19] = False  # never visible
    per_kp = per_keypoint_error_m([pred], [conf], [gt], [vis], PITCH, CFG)
    assert per_kp.shape == (NUM_KEYPOINTS,)
    assert per_kp[11] == pytest.approx(2.0, abs=1e-6)
    assert per_kp[0] == pytest.approx(0.0, abs=1e-6)
    assert math.isnan(per_kp[19])


def test_per_keypoint_error_averages_over_frames() -> None:
    f1 = _frame((10.0, 0.0))
    f2 = _frame((30.0, 0.0))
    pred, conf, gt, vis = _split([f1, f2])
    per_kp = per_keypoint_error_m(pred, conf, gt, vis, PITCH, CFG)
    assert per_kp[5] == pytest.approx(2.0, abs=1e-6)


def _detection() -> DetectionMetrics:
    return build_detection_metrics(
        0.8,
        0.5,
        {
            "ball": ClassMetrics(map50=0.4, map50_95=0.2, precision=0.6, recall=0.35),
            "player": ClassMetrics(map50=0.9, map50_95=0.7, precision=0.9, recall=0.88),
        },
    )


def test_ball_recall_comes_from_the_ball_class() -> None:
    assert _detection().ball_recall == 0.35


def test_missing_ball_class_raises() -> None:
    cm = ClassMetrics(map50=0.9, map50_95=0.7, precision=0.9, recall=0.88)
    with pytest.raises(ValueError, match="ball"):
        build_detection_metrics(0.8, 0.5, {"player": cm})


def test_metrics_json_round_trip(tmp_path: Path) -> None:
    det = _detection()
    write_metrics_json(det, tmp_path / "d.json")
    assert read_metrics_json(tmp_path / "d.json", "detect") == det
    pitch = PitchMetrics(
        pose_map50=0.7,
        pose_map50_95=0.4,
        mean_reprojection_error_m=None,
        frames_with_homography=0.0,
        per_keypoint_error_m=[0.1, None],
    )
    write_metrics_json(pitch, tmp_path / "p.json")
    assert read_metrics_json(tmp_path / "p.json", "pose") == pitch


def test_models_reject_nan_and_extra_fields() -> None:
    with pytest.raises(ValidationError):
        PitchMetrics(
            pose_map50=math.nan,
            pose_map50_95=0.4,
            mean_reprojection_error_m=None,
            frames_with_homography=0.0,
        )
    with pytest.raises(ValidationError):
        ClassMetrics(map50=0.1, map50_95=0.1, precision=0.1, recall=0.1, extra=1)  # type: ignore[call-arg]
