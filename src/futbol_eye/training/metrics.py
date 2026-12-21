"""Test-split evaluation metrics. Pure: no Ultralytics import, fully unit-tested."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from futbol_eye.config import PitchConfig
from futbol_eye.domain.types import XY_DIMS, FloatArray
from futbol_eye.pitch.homography import fit_homography, project
from futbol_eye.pitch.model import NUM_KEYPOINTS, PitchModel

BALL_CLASS = "ball"
EvalTask = Literal["detect", "pose"]


class _Frozen(BaseModel):
    # NaN is not valid JSON: a non-measurable value is None.
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class ClassMetrics(_Frozen):
    map50: float
    map50_95: float
    precision: float
    recall: float


class DetectionMetrics(_Frozen):
    map50: float
    map50_95: float
    per_class: dict[str, ClassMetrics]
    ball_recall: float


class PitchMetrics(_Frozen):
    pose_map50: float
    pose_map50_95: float
    mean_reprojection_error_m: float | None
    frames_with_homography: float
    # None where a keypoint was never visible in a fitted frame.
    per_keypoint_error_m: list[float | None] | None = None


def build_detection_metrics(
    map50: float, map50_95: float, per_class: dict[str, ClassMetrics]
) -> DetectionMetrics:
    """Assemble detection metrics; ``ball_recall`` is the recall of the ``ball`` class."""
    if BALL_CLASS not in per_class:
        raise ValueError(f"per-class results have no {BALL_CLASS!r} class: {sorted(per_class)}")
    return DetectionMetrics(
        map50=map50,
        map50_95=map50_95,
        per_class=per_class,
        ball_recall=per_class[BALL_CLASS].recall,
    )


def _validate(
    pred_kpts: Sequence[FloatArray],
    pred_conf: Sequence[FloatArray],
    gt_kpts: Sequence[FloatArray],
    gt_visible: Sequence[NDArray[np.bool_]],
) -> None:
    if not len(pred_kpts) == len(pred_conf) == len(gt_kpts) == len(gt_visible):
        raise ValueError("inputs must have the same number of frames")
    kpt_shape = (NUM_KEYPOINTS, XY_DIMS)
    vec_shape = (NUM_KEYPOINTS,)
    for name, items, shape in (
        ("pred_kpts", pred_kpts, kpt_shape),
        ("pred_conf", pred_conf, vec_shape),
        ("gt_kpts", gt_kpts, kpt_shape),
        ("gt_visible", gt_visible, vec_shape),
    ):
        for i, item in enumerate(items):
            if item.shape != shape:
                raise ValueError(f"{name}[{i}] must have shape {shape}, got {item.shape}")


def _frame_errors(  # noqa: PLR0913, PLR0917 - signature fixed by the plan
    pred_kpts: Sequence[FloatArray],
    pred_conf: Sequence[FloatArray],
    gt_kpts: Sequence[FloatArray],
    gt_visible: Sequence[NDArray[np.bool_]],
    pitch: PitchModel,
    cfg: PitchConfig,
) -> tuple[FloatArray, NDArray[np.bool_]]:
    """Per-frame, per-keypoint error in metres (frames, 32) and the fitted-frame mask.

    NaN marks a keypoint that is not scored: invisible in the ground truth, or the whole
    frame has no usable homography. A frame counts as fitted only if a fit exists AND
    ``is_reliable(cfg)``, because that is the gate the pipeline applies before using H.
    """
    _validate(pred_kpts, pred_conf, gt_kpts, gt_visible)
    world = pitch.keypoints()
    errors = np.full((len(pred_kpts), NUM_KEYPOINTS), np.nan, dtype=np.float64)
    fitted = np.zeros(len(pred_kpts), dtype=bool)
    for i, (kpts, conf, gt, visible) in enumerate(
        zip(pred_kpts, pred_conf, gt_kpts, gt_visible, strict=True)
    ):
        fit = fit_homography(kpts, conf, pitch, cfg)
        if fit is None or not fit.is_reliable(cfg):
            continue
        fitted[i] = True
        projected = project(fit.matrix, gt[visible])
        errors[i, visible] = np.linalg.norm(projected - world[visible], axis=1)
    return errors, fitted


def homography_error_on_split(  # noqa: PLR0913, PLR0917 - signature fixed by the plan
    pred_kpts: Sequence[FloatArray],
    pred_conf: Sequence[FloatArray],
    gt_kpts: Sequence[FloatArray],
    gt_visible: Sequence[NDArray[np.bool_]],
    pitch: PitchModel,
    cfg: PitchConfig,
) -> tuple[float, float]:
    """Mean metric error of visible GT keypoints under the predicted homography.

    Returns ``(mean_error_m, share_of_frames_with_homography)``. The mean is pooled over all
    visible GT keypoints of all fitted frames; it is NaN when no frame has a homography.
    """
    errors, fitted = _frame_errors(pred_kpts, pred_conf, gt_kpts, gt_visible, pitch, cfg)
    scored = errors[np.isfinite(errors)]
    mean = float(scored.mean()) if scored.size else float("nan")
    share = float(fitted.mean()) if fitted.size else 0.0
    return mean, share


def per_keypoint_error_m(  # noqa: PLR0913, PLR0917 - signature fixed by the plan
    pred_kpts: Sequence[FloatArray],
    pred_conf: Sequence[FloatArray],
    gt_kpts: Sequence[FloatArray],
    gt_visible: Sequence[NDArray[np.bool_]],
    pitch: PitchModel,
    cfg: PitchConfig,
) -> FloatArray:
    """NaN-mean error per keypoint index, shape (32,); NaN where never scored."""
    errors, _ = _frame_errors(pred_kpts, pred_conf, gt_kpts, gt_visible, pitch, cfg)
    scored = np.isfinite(errors)
    counts = scored.sum(axis=0)
    sums = np.where(scored, errors, 0.0).sum(axis=0)
    return np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)


def write_metrics_json(metrics: DetectionMetrics | PitchMetrics, path: Path) -> None:
    path.write_text(metrics.model_dump_json(indent=2) + "\n", encoding="utf-8")


def read_metrics_json(path: Path, kind: EvalTask) -> DetectionMetrics | PitchMetrics:
    text = path.read_text(encoding="utf-8")
    if kind == "detect":
        return DetectionMetrics.model_validate_json(text)
    return PitchMetrics.model_validate_json(text)
