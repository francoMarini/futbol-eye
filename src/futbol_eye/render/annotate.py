"""Per-frame annotation: boxes, track-id and speed labels, ball trail and possession bar.

Every drawn box gets a `#<track_id>` label above it (spec §7.7). Missing data is hidden, not
zeroed: a NaN or absent speed draws no speed label under the box. A player (or
goalkeeper) whose track id is missing from `teams` is drawn in the referee colour, because
`RenderConfig` defines no neutral colour. Every pixel size scales with the frame height, so
small and portrait frames keep the bar, labels and boxes in proportion.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping

import cv2
import numpy as np
import supervision as sv
from numpy.typing import NDArray

from futbol_eye.config import BgrColor, RenderConfig
from futbol_eye.domain.types import XY_DIMS, FloatArray, Role, Tracks

# Frame height the base sizes below are tuned for, px.
_REFERENCE_HEIGHT = 720
_BOX_THICKNESS = 2
_TRAIL_THICKNESS = 3
_BALL_RADIUS = 5
_LABEL_THICKNESS = 1
_LABEL_PADDING = 4
_INTERPOLATED_BLEND = 0.5
_MIN_PX = 1
_BGR_CHANNELS = 3
_FRAME_NDIM = 3


def _scaled(base: float, height: int) -> int:
    return max(_MIN_PX, round(base * height / _REFERENCE_HEIGHT))


def _sv_color(bgr: BgrColor) -> sv.Color:
    return sv.Color(r=bgr[2], g=bgr[1], b=bgr[0])


def _box_color(role: Role, team: int | None, cfg: RenderConfig) -> BgrColor:
    if role is Role.REFEREE or team is None or not 0 <= team < len(cfg.team_colors_bgr):
        return cfg.referee_color_bgr
    return cfg.team_colors_bgr[team]


def _draw_boxes(
    scene: NDArray[np.uint8],
    tracks: Tracks,
    teams: Mapping[int, int],
    speeds_kmh: Mapping[int, float],
    cfg: RenderConfig,
) -> None:
    height = scene.shape[0]
    keep = np.array([r is not Role.BALL for r in tracks.roles], dtype=np.bool_)
    shown = tracks.filter(keep)
    if len(shown) == 0:
        return
    colors = [
        _box_color(role, teams.get(int(tid)), cfg)
        for role, tid in zip(shown.roles, shown.track_ids, strict=True)
    ]
    dets = sv.Detections(xyxy=shown.xyxy, tracker_id=shown.track_ids)
    palette = sv.ColorPalette([_sv_color(c) for c in colors])
    sv.BoxAnnotator(
        color=palette,
        thickness=_scaled(_BOX_THICKNESS, height),
        color_lookup=sv.ColorLookup.INDEX,
    ).annotate(scene, dets)

    _draw_labels(
        scene,
        shown.xyxy,
        [f"#{int(tid)}" for tid in shown.track_ids],
        colors,
        sv.Position.TOP_CENTER,
        cfg,
    )
    labelled = [
        i
        for i, tid in enumerate(shown.track_ids)
        if math.isfinite(speeds_kmh.get(int(tid), math.nan))
    ]
    if not labelled:
        return
    _draw_labels(
        scene,
        shown.xyxy[labelled],
        [f"{speeds_kmh[int(shown.track_ids[i])]:.1f} km/h" for i in labelled],
        [colors[i] for i in labelled],
        sv.Position.BOTTOM_CENTER,
        cfg,
    )


def _draw_labels(  # noqa: PLR0913, PLR0917 - private helper, one argument per label property
    scene: NDArray[np.uint8],
    xyxy: FloatArray,
    labels: list[str],
    colors: list[BgrColor],
    position: sv.Position,
    cfg: RenderConfig,
) -> None:
    """Draw one text label per box at `position`, on a background of the box colour."""
    height = scene.shape[0]
    sv.LabelAnnotator(
        color=sv.ColorPalette([_sv_color(c) for c in colors]),
        color_lookup=sv.ColorLookup.INDEX,
        text_scale=cfg.label_font_scale * height / _REFERENCE_HEIGHT,
        text_thickness=_scaled(_LABEL_THICKNESS, height),
        text_padding=_scaled(_LABEL_PADDING, height),
        text_position=position,
    ).annotate(scene, sv.Detections(xyxy=xyxy), labels=labels)


def _draw_trail(
    scene: NDArray[np.uint8],
    trail: FloatArray,
    interpolated: NDArray[np.bool_],
    cfg: RenderConfig,
) -> None:
    height = scene.shape[0]
    pts = np.asarray(trail, dtype=np.float64).reshape(-1, XY_DIMS)
    flags = np.asarray(interpolated, dtype=np.bool_)
    if flags.shape != (len(pts),):
        raise ValueError(f"trail_interpolated must have shape ({len(pts)},), got {flags.shape}")
    ok = np.isfinite(pts).all(axis=1)
    base = np.array(cfg.ball_color_bgr, dtype=np.float64)
    thickness = _scaled(_TRAIL_THICKNESS, height)
    for i in range(1, len(pts)):
        if not (ok[i - 1] and ok[i]):
            continue
        color = base * _INTERPOLATED_BLEND if flags[i] else base
        cv2.line(
            scene,
            (round(pts[i - 1, 0]), round(pts[i - 1, 1])),
            (round(pts[i, 0]), round(pts[i, 1])),
            tuple(int(c) for c in color),
            thickness,
            cv2.LINE_AA,
        )
    last = np.flatnonzero(ok)
    if len(last):
        x, y = pts[last[-1]]
        cv2.circle(
            scene,
            (round(x), round(y)),
            _scaled(_BALL_RADIUS, height),
            cfg.ball_color_bgr,
            -1,
            cv2.LINE_AA,
        )


def possession_bar_extents(
    width: int, possession: Mapping[int, float], n_teams: int
) -> list[tuple[int, int]]:
    """Pixel [x0, x1) of each team segment; empty when there is no possession to show."""
    shares = [max(0.0, float(possession.get(t, 0.0))) for t in range(n_teams)]
    total = sum(shares)
    if not math.isfinite(total) or total <= 0.0:
        return []
    edges = [0]
    acc = 0.0
    for share in shares[:-1]:
        acc += share
        edges.append(round(width * acc / total))
    edges.append(width)
    return list(itertools.pairwise(edges))


def _draw_possession(
    scene: NDArray[np.uint8], possession: Mapping[int, float], cfg: RenderConfig
) -> None:
    height, width = scene.shape[:2]
    bar_h = max(_MIN_PX, round(height * cfg.possession_bar_height_fraction))
    top = height - bar_h
    for team, (x0, x1) in enumerate(
        possession_bar_extents(width, possession, len(cfg.team_colors_bgr))
    ):
        if x1 > x0:
            scene[top:height, x0:x1] = cfg.team_colors_bgr[team]


def draw_frame(  # noqa: PLR0913, PLR0917 - signature fixed by the plan
    frame: NDArray[np.uint8],
    tracks: Tracks,
    teams: Mapping[int, int],
    speeds_kmh: Mapping[int, float],
    ball_trail: FloatArray,
    trail_interpolated: NDArray[np.bool_],
    possession: Mapping[int, float],
    cfg: RenderConfig,
) -> NDArray[np.uint8]:
    """Return a new annotated copy of a BGR `frame`; the input is never modified."""
    if frame.ndim != _FRAME_NDIM or frame.shape[2] != _BGR_CHANNELS or frame.dtype != np.uint8:
        raise ValueError(f"frame must be uint8 (H, W, 3), got {frame.dtype} {frame.shape}")
    scene = np.ascontiguousarray(frame).copy()
    _draw_boxes(scene, tracks, teams, speeds_kmh, cfg)
    _draw_trail(scene, ball_trail, trail_interpolated, cfg)
    _draw_possession(scene, possession, cfg)
    return scene
