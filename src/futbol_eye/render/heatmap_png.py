"""Per-team heatmap PNG over pitch lines, drawn with OpenCV only."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from futbol_eye.domain.types import FloatArray
from futbol_eye.pitch.model import PitchModel

# Panel resolution, px per metre, and gap between panels, px.
_PX_PER_M = 8
_GAP_PX = 12
_LINE_THICKNESS = 1
_PITCH_BGR = (40, 90, 40)
_LINE_BGR = (235, 235, 235)
_BACKGROUND_BGR = (24, 24, 24)
# Heat is blended over the pitch with weight proportional to intensity, up to this maximum.
_MAX_HEAT_ALPHA = 0.85
_UINT8_MAX = 255


def _panel(heat: FloatArray, pitch: PitchModel) -> NDArray[np.uint8]:
    w = round(pitch.length_m * _PX_PER_M)
    h = round(pitch.width_m * _PX_PER_M)
    panel = np.empty((h, w, 3), dtype=np.uint8)
    panel[:] = _PITCH_BGR
    norm = np.clip(np.nan_to_num(np.asarray(heat, dtype=np.float64), nan=0.0), 0.0, 1.0)
    if norm.size and norm.max() > 0.0:
        big = cv2.resize(norm, (w, h), interpolation=cv2.INTER_LINEAR)
        colored = cv2.applyColorMap((big * _UINT8_MAX).astype(np.uint8), cv2.COLORMAP_JET)
        alpha = (big * _MAX_HEAT_ALPHA)[..., None]
        panel = (panel * (1.0 - alpha) + colored * alpha).astype(np.uint8)
    scale = np.array([w / pitch.length_m, h / pitch.width_m])
    for a, b in pitch.lines():
        pa, pb = np.rint(a * scale).astype(int), np.rint(b * scale).astype(int)
        cv2.line(
            panel, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), _LINE_BGR, _LINE_THICKNESS
        )
    return panel


def write_heatmap_png(heatmaps: Mapping[int, FloatArray], pitch: PitchModel, path: Path) -> None:
    """Write one panel per team, ordered by team id, side by side.

    A team whose heatmap is all zeros still gets a panel (pitch lines only).
    """
    if not heatmaps:
        raise ValueError("heatmaps must contain at least one team")
    panels = [_panel(heatmaps[team], pitch) for team in sorted(heatmaps)]
    h = panels[0].shape[0]
    gap = np.empty((h, _GAP_PX, 3), dtype=np.uint8)
    gap[:] = _BACKGROUND_BGR
    parts: list[NDArray[np.uint8]] = []
    for i, p in enumerate(panels):
        if i:
            parts.append(gap)
        parts.append(p)
    image = np.hstack(parts)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"could not write heatmap PNG to {path}")
