"""Fit an image-to-pitch homography from detected keypoints."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from futbol_eye.config import PitchConfig
from futbol_eye.domain.types import XY_DIMS, FloatArray
from futbol_eye.pitch.model import PitchModel

_MIN_POINTS = 4
_MATRIX_SHAPE = (3, 3)
_POINTS_NDIM = 2


@dataclass(frozen=True, eq=False)
class HomographyFit:
    """A fitted homography with quality metrics; compares and hashes by identity (ndarray)."""

    matrix: FloatArray  # 3x3, image pixels -> pitch metres
    rms_error_m: float  # over the RANSAC inliers only
    n_inliers: int
    n_points: int  # confident, finite keypoints given to RANSAC (inliers and outliers)

    def __post_init__(self) -> None:
        if not 0 <= self.n_inliers <= self.n_points:
            raise ValueError(
                f"n_inliers must be in [0, n_points], got {self.n_inliers} of {self.n_points}"
            )

    def is_reliable(self, cfg: PitchConfig) -> bool:
        """True when the fit is redundant, most confident keypoints agree and the rms is small.

        The rms alone proves little: it covers the inliers only, and 4 points always fit exactly.
        """
        return (
            self.n_inliers >= cfg.min_inliers
            and self.n_inliers / self.n_points >= cfg.min_inlier_ratio
            and self.rms_error_m <= cfg.max_rms_error_m
        )


def project(matrix: FloatArray, points: FloatArray) -> FloatArray:
    """Apply a 3x3 homography to (N, 2) points; an empty (0, 2) input returns (0, 2)."""
    if matrix.shape != _MATRIX_SHAPE:
        raise ValueError(f"matrix must have shape (3, 3), got {matrix.shape}")
    if points.ndim != _POINTS_NDIM or points.shape[1] != XY_DIMS:
        raise ValueError(f"points must have shape (N, 2), got {points.shape}")
    if points.shape[0] == 0:
        return np.zeros((0, XY_DIMS), dtype=np.float64)
    homogeneous = np.hstack([points, np.ones((points.shape[0], 1))])
    mapped = homogeneous @ matrix.T
    return np.asarray(mapped[:, :XY_DIMS] / mapped[:, XY_DIMS:], dtype=np.float64)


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
    keep = (confidences >= cfg.keypoint_conf) & np.all(np.isfinite(image_points), axis=1)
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
    return HomographyFit(
        matrix=matrix, rms_error_m=rms, n_inliers=int(inliers.sum()), n_points=int(keep.sum())
    )


def _is_degenerate(points: FloatArray, tol_m: float) -> bool:
    """True when fewer than 4 points, or a line through two of them covers all but at most one.

    Homographies preserve collinearity, so this is checked on the pitch-side points.
    """
    n = points.shape[0]
    if n < _MIN_POINTS:
        return True
    a = points[:, None, :]  # (n, 1, 2) line start
    d = points[None, :, :] - a  # (n, n, 2) line direction for pair (i, j)
    length = np.linalg.norm(d, axis=2)  # (n, n)
    rel = points[None, :, :] - a  # (n, n, 2): point k relative to i, indexed [i, k]
    # dist[i, j, k] = distance of point k to the line through i and j.
    cross = np.abs(d[:, :, None, 0] * rel[:, None, :, 1] - d[:, :, None, 1] * rel[:, None, :, 0])
    safe = np.where(length > 0, length, 1.0)[:, :, None]
    dist = np.where(length[:, :, None] > 0, cross / safe, np.linalg.norm(rel, axis=2)[:, None, :])
    covered = (dist <= tol_m).sum(axis=2)  # (n, n)
    return bool((covered >= n - 1).any())


def _solve(
    src: FloatArray, dst: FloatArray, cfg: PitchConfig
) -> tuple[FloatArray, NDArray[np.bool_]] | None:
    """RANSAC fit; None when the points or the resulting matrix are degenerate."""
    if _is_degenerate(dst, cfg.collinearity_tol_m):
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
    if _is_degenerate(dst[inliers], cfg.collinearity_tol_m):
        return None
    return matrix, inliers
