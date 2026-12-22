"""Per-frame annotation: boxes, labels, ball marker, possessor ring and possession bar.

A triangle above the ball marks where it is, dimmer when that position is interpolated. An
ellipse on the ground, in the colour of the player's box, marks the player who has the ball in
that same frame. The caller says who that is: nothing here works out possession.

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
from futbol_eye.render.palette import TeamColors, label_text_color

# Frame height the base sizes below are tuned for, px.
_REFERENCE_HEIGHT = 720
_BOX_THICKNESS = 2
# Ball marker: the gap runs from the ball centre to the tip, and clears a ball up to 12 px wide.
_MARKER_GAP = 11
_MARKER_HEIGHT = 13
_MARKER_HALF_WIDTH = 8
_MARKER_OUTLINE = 1
_RING_THICKNESS = 2
# Ring width in box widths, and its height as a share of its width (perspective of the ground).
_RING_BOX_WIDTHS = 2.0
_RING_FLATNESS = 0.35
_FULL_TURN_DEG = 360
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


def _box_color(
    role: Role, team: int | None, team_colors: TeamColors, cfg: RenderConfig
) -> BgrColor:
    if role is Role.REFEREE or team is None or not 0 <= team < len(team_colors):
        return cfg.referee_color_bgr
    return team_colors[team]


def _draw_boxes(  # noqa: PLR0913, PLR0917 - private helper, one argument per input
    scene: NDArray[np.uint8],
    tracks: Tracks,
    teams: Mapping[int, int],
    speeds_kmh: Mapping[int, float],
    team_colors: TeamColors,
    cfg: RenderConfig,
) -> None:
    height = scene.shape[0]
    keep = np.array([r is not Role.BALL for r in tracks.roles], dtype=np.bool_)
    shown = tracks.filter(keep)
    if len(shown) == 0:
        return
    colors = [
        _box_color(role, teams.get(int(tid)), team_colors, cfg)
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
    """Draw one text label per box at `position`, on a background of the box colour.

    The text is dark or light, whichever reads better on that background.
    """
    height = scene.shape[0]
    sv.LabelAnnotator(
        color=sv.ColorPalette([_sv_color(c) for c in colors]),
        text_color=sv.ColorPalette([_sv_color(label_text_color(c, cfg)) for c in colors]),
        color_lookup=sv.ColorLookup.INDEX,
        text_scale=cfg.label_font_scale * height / _REFERENCE_HEIGHT,
        text_thickness=_scaled(_LABEL_THICKNESS, height),
        text_padding=_scaled(_LABEL_PADDING, height),
        text_position=position,
    ).annotate(scene, sv.Detections(xyxy=xyxy), labels=labels)


def _draw_owner_ring(  # noqa: PLR0913, PLR0917 - private helper, one argument per input
    scene: NDArray[np.uint8],
    tracks: Tracks,
    teams: Mapping[int, int],
    owner_id: int | None,
    team_colors: TeamColors,
    cfg: RenderConfig,
) -> None:
    """Draw a flat ellipse at the owner's feet; nothing when the owner has no box here."""
    for box, role, tid in zip(tracks.xyxy, tracks.roles, tracks.track_ids, strict=True):
        if int(tid) != owner_id:
            continue
        x1, _, x2, y2 = box
        half_width = (x2 - x1) * _RING_BOX_WIDTHS / 2
        cv2.ellipse(
            scene,
            (round((x1 + x2) / 2), round(y2)),
            (max(_MIN_PX, round(half_width)), max(_MIN_PX, round(half_width * _RING_FLATNESS))),
            0,
            0,
            _FULL_TURN_DEG,
            _box_color(role, teams.get(int(tid)), team_colors, cfg),
            _scaled(_RING_THICKNESS, scene.shape[0]),
            cv2.LINE_AA,
        )


def _draw_ball_marker(
    scene: NDArray[np.uint8], ball_xy: FloatArray, interpolated: bool, cfg: RenderConfig
) -> None:
    """Draw an outlined triangle whose tip stops just above the ball; nothing without a ball."""
    xy = np.asarray(ball_xy, dtype=np.float64)
    if xy.shape != (XY_DIMS,):
        raise ValueError(f"ball_xy must have shape ({XY_DIMS},), got {xy.shape}")
    if not np.isfinite(xy).all():
        return
    height = scene.shape[0]
    x, tip = round(xy[0]), round(xy[1]) - _scaled(_MARKER_GAP, height)
    half_width = _scaled(_MARKER_HALF_WIDTH, height)
    top = tip - _scaled(_MARKER_HEIGHT, height)
    triangle = np.array([[x - half_width, top], [x + half_width, top], [x, tip]], dtype=np.int32)
    blend = _INTERPOLATED_BLEND if interpolated else 1.0
    fill = tuple(round(c * blend) for c in cfg.ball_color_bgr)
    # The outline is centred on the edge, so it goes first and the fill keeps its full size.
    outline = 2 * _scaled(_MARKER_OUTLINE, height) + 1
    cv2.polylines(scene, [triangle], True, cfg.ball_outline_color_bgr, outline, cv2.LINE_AA)
    cv2.fillPoly(scene, [triangle], fill, cv2.LINE_AA)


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
    scene: NDArray[np.uint8],
    possession: Mapping[int, float],
    team_colors: TeamColors,
    cfg: RenderConfig,
) -> None:
    height, width = scene.shape[:2]
    bar_h = max(_MIN_PX, round(height * cfg.possession_bar_height_fraction))
    top = height - bar_h
    for team, (x0, x1) in enumerate(possession_bar_extents(width, possession, len(team_colors))):
        if x1 > x0:
            scene[top:height, x0:x1] = team_colors[team]


def draw_frame(  # noqa: PLR0913, PLR0917 - signature fixed by the plan
    frame: NDArray[np.uint8],
    tracks: Tracks,
    teams: Mapping[int, int],
    speeds_kmh: Mapping[int, float],
    ball_xy: FloatArray,
    ball_interpolated: bool,
    owner_id: int | None,
    possession: Mapping[int, float],
    team_colors: TeamColors,
    cfg: RenderConfig,
) -> NDArray[np.uint8]:
    """Return a new annotated copy of a BGR `frame`; the input is never modified.

    `ball_xy` is the ball centre in this frame, shape (2,), NaN when there is no ball.
    `owner_id` is the track id of the player who has the ball in this frame, or None.
    `team_colors` are the colours of teams 0 and 1: boxes, labels, ring and possession bar.
    """
    if frame.ndim != _FRAME_NDIM or frame.shape[2] != _BGR_CHANNELS or frame.dtype != np.uint8:
        raise ValueError(f"frame must be uint8 (H, W, 3), got {frame.dtype} {frame.shape}")
    scene = np.ascontiguousarray(frame).copy()
    _draw_owner_ring(scene, tracks, teams, owner_id, team_colors, cfg)
    _draw_boxes(scene, tracks, teams, speeds_kmh, team_colors, cfg)
    _draw_ball_marker(scene, ball_xy, ball_interpolated, cfg)
    _draw_possession(scene, possession, team_colors, cfg)
    return scene
