"""Fit an image-to-pitch homography from detected keypoints."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from futbol_eye.config import PitchConfig
from futbol_eye.domain.types import FloatArray
from futbol_eye.pitch.model import PitchModel

_MIN_RANK = 2
_MATRIX_SHAPE = (3, 3)
_POINT_DIMS = 2


@dataclass(frozen=True)
class HomographyFit:
    """A fitted homography with quality metrics."""

    matrix: FloatArray  # 3x3, image pixels -> pitch metres
    rms_error_m: float
    n_inliers: int

    def is_reliable(self, cfg: PitchConfig) -> bool:
        return self.rms_error_m <= cfg.max_rms_error_m and self.n_inliers >= cfg.min_inliers


def project(matrix: FloatArray, points: FloatArray) -> FloatArray:
    """Apply a 3x3 homography to (N, 2) points; an empty (0, 2) input returns (0, 2)."""
    if matrix.shape != _MATRIX_SHAPE:
        raise ValueError(f"matrix must have shape (3, 3), got {matrix.shape}")
    if points.ndim != _POINT_DIMS or points.shape[1] != _POINT_DIMS:
        raise ValueError(f"points must have shape (N, 2), got {points.shape}")
    if points.shape[0] == 0:
        return np.zeros((0, _POINT_DIMS), dtype=np.float64)
    homogeneous = np.hstack([points, np.ones((points.shape[0], 1))])
    mapped = homogeneous @ matrix.T
    return np.asarray(mapped[:, :_POINT_DIMS] / mapped[:, _POINT_DIMS:], dtype=np.float64)


def fit_homography(
    image_points: FloatArray,
    confidences: FloatArray,
    pitch: PitchModel,
    cfg: PitchConfig,
) -> HomographyFit | None:
    """Fit image -> pitch from keypoints aligned with `pitch.keypoints()`.

    Returns None when too few confident points remain or the configuration is degenerate.
    """
    world = pitch.keypoints()
    if image_points.shape != world.shape or confidences.shape != (world.shape[0],):
        raise ValueError(
            f"expected image_points of shape {world.shape} and confidences of shape "
            f"({world.shape[0]},), got {image_points.shape} and {confidences.shape}"
        )
    keep = confidences >= cfg.keypoint_conf
    if int(keep.sum()) < cfg.min_points:
        return None
    src = image_points[keep]
    dst = world[keep]
    result = _solve(src, dst, cfg)
    if result is None:
        return None
    matrix, inliers = result
    residual = project(matrix, src[inliers]) - dst[inliers]
    rms = float(np.sqrt(np.mean(np.sum(residual**2, axis=1))))
    return HomographyFit(matrix=matrix, rms_error_m=rms, n_inliers=int(inliers.sum()))


def _solve(
    src: FloatArray, dst: FloatArray, cfg: PitchConfig
) -> tuple[FloatArray, NDArray[np.bool_]] | None:
    """RANSAC fit; None when the points or the resulting matrix are degenerate."""
    if np.linalg.matrix_rank(src - src.mean(axis=0)) < _MIN_RANK:
        return None
    matrix, mask = cv2.findHomography(src, dst, cv2.RANSAC, cfg.ransac_reproj_threshold_m)
    if matrix is None or mask is None:
        return None
    matrix = np.asarray(matrix, dtype=np.float64)
    norm = float(np.linalg.norm(matrix))
    if not np.all(np.isfinite(matrix)) or norm == 0.0:
        return None
    if abs(float(np.linalg.det(matrix / norm))) < cfg.min_homography_det:
        return None
    inliers = mask.ravel().astype(bool)
    if not inliers.any():
        return None
    return matrix, inliers
