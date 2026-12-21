"""Per-team occupancy heatmap on the pitch."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

from futbol_eye.config import MetricsConfig
from futbol_eye.domain.types import FloatArray, as_points
from futbol_eye.pitch.model import PitchModel


def team_heatmap(points_m: FloatArray, pitch: PitchModel, cfg: MetricsConfig) -> FloatArray:
    """Occupancy heatmap of pitch positions, shape (bins_y, bins_x), maximum 1.

    `points_m` must be (N, 2) (a flat empty array is accepted); any other shape raises.
    `cfg.heatmap_bins` is (x_bins, y_bins). Points that are non-finite or outside the pitch
    are dropped. The Gaussian blur uses `mode="constant"`, so mass near an edge is lost rather
    than wrapped to the opposite side. An empty input, or one where everything was dropped,
    gives all zeros (never NaN).
    """
    bins_x, bins_y = cfg.heatmap_bins
    pts = as_points(points_m, "points_m")
    inside = (
        np.isfinite(pts).all(axis=1)
        & (pts[:, 0] >= 0.0)
        & (pts[:, 0] <= pitch.length_m)
        & (pts[:, 1] >= 0.0)
        & (pts[:, 1] <= pitch.width_m)
    )
    pts = pts[inside]
    if len(pts) == 0:
        return np.zeros((bins_y, bins_x), dtype=np.float64)
    hist, _, _ = np.histogram2d(
        pts[:, 1],
        pts[:, 0],
        bins=(bins_y, bins_x),
        range=((0.0, pitch.width_m), (0.0, pitch.length_m)),
    )
    blurred = gaussian_filter(hist, sigma=cfg.heatmap_sigma, mode="constant", cval=0.0)
    peak = float(blurred.max())
    result: FloatArray = blurred / peak if peak > 0.0 else np.zeros_like(blurred)
    return result
