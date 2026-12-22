"""Pass 1: per frame, detect, track and check for cuts; fit the homography if the pitch model is on.

Only small per-frame arrays are kept (boxes, ids, shirt colours, pitch positions, the 3x3
homography and the camera polygon), never a decoded frame beyond the previous one needed for the
cut check.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from futbol_eye.ball.path import BallCandidates, ball_candidates
from futbol_eye.config import PipelineConfig, TeamsConfig
from futbol_eye.domain.types import (
    XY_DIMS,
    FloatArray,
    IntArray,
    KitColor,
    Role,
    Tracks,
    bottom_center,
)
from futbol_eye.io.video import InvalidVideoError, iter_frames
from futbol_eye.pipeline.types import PipelineComponents
from futbol_eye.pitch.homography import fit_homography, project
from futbol_eye.pitch.scene_cut import is_scene_cut
from futbol_eye.pitch.tracker import LOST_HOMOGRAPHY, FrameHomography, HomographyTracker
from futbol_eye.teams.crops import torso_crop
from futbol_eye.teams.kit_color import crop_kit_color

_PEOPLE = (Role.PLAYER, Role.GOALKEEPER, Role.REFEREE)
_W_ROW = 2  # row of the homography that gives the projective depth w


@dataclass(frozen=True, eq=False)
class FrameRecord:
    """What pass 1 keeps of one frame. Holds ndarrays, so compares by identity.

    `tracks` carries clip-unique ids. `kit_colors` is the shirt colour read in each box, None
    where its torso crop is empty. `foot_pitch` (N, 2) is the pitch position of each box's
    bottom-centre, NaN where there is no homography or the point is not on the visible ground.
    Without a pitch model `homography` is LOST in every frame.
    `ball_candidates` are all the ball boxes: which one is the ball is decided after pass 1.
    `scene_cut` is True when a cut lies between the previous frame and this one.
    """

    tracks: Tracks
    kit_colors: tuple[KitColor | None, ...]
    foot_pitch: FloatArray
    ball_candidates: BallCandidates
    homography: FrameHomography
    scene_cut: bool


@dataclass(frozen=True, eq=False)
class Scan:
    records: tuple[FrameRecord, ...]
    frame_size: tuple[int, int]  # (width, height) of the processed frames

    @property
    def breaks(self) -> NDArray[np.bool_]:
        """Scene-cut mask; `breaks[i]` True means a cut between frames i-1 and i."""
        return np.array([r.scene_cut for r in self.records], dtype=np.bool_)


def project_on_ground(
    fh: FrameHomography, points: FloatArray, frame_size: tuple[int, int], margin_rel: float
) -> FloatArray:
    """Pitch position of image `points` (N, 2) that lie on the visible ground; NaN elsewhere.

    With the horizon in the frame, a point above it has a projective depth w of the wrong sign
    and would map to a mirrored pitch position. A point counts as ground when its w has the
    sign of w at the bottom-centre pixel and is at least `margin_rel` times it: the same test
    `HomographyTracker` uses to cut the camera polygon at the horizon.
    """
    out = np.full((len(points), XY_DIMS), np.nan)
    if fh.matrix is None or len(points) == 0:
        return out
    width, height = frame_size
    w_row = fh.matrix[_W_ROW]
    w_ref = float(w_row[0] * width / 2.0 + w_row[1] * height + w_row[2])
    w = points @ w_row[:XY_DIMS] + w_row[XY_DIMS]
    ground = (
        np.isfinite(points).all(axis=1)
        & (w_ref != 0.0)
        & (w * np.sign(w_ref) >= margin_rel * abs(w_ref))
    )
    out[ground] = project(fh.matrix, points[ground])
    return out


class _ShotIds:
    """Makes track ids unique over the clip.

    A tracker reset on a scene cut may hand out the same ids again, which would merge two
    people into one track. The first shot keeps the tracker's ids; every later shot maps each
    raw id to a new id above all ids used so far.
    """

    def __init__(self) -> None:
        self._map: dict[int, int] | None = None
        self._next = 0

    def new_shot(self) -> None:
        self._map = {}

    def __call__(self, raw: IntArray) -> IntArray:
        out: list[int] = []
        for value in raw:
            r = int(value)
            if self._map is None:
                g = r
            elif r in self._map:
                g = self._map[r]
            else:
                g = self._map[r] = self._next
            self._next = max(self._next, g + 1)
            out.append(g)
        return np.array(out, dtype=np.int64)


def _kit_colors(
    frame: NDArray[np.uint8], tracks: Tracks, cfg: TeamsConfig
) -> tuple[KitColor | None, ...]:
    inset = cfg.torso_inset_fraction
    return tuple(
        crop_kit_color(torso_crop(frame, box, inset_fraction=inset), cfg) for box in tracks.xyxy
    )


def scan_clip(
    video: Path,
    components: PipelineComponents,
    cfg: PipelineConfig,
    fps: float,
    on_frame: Callable[[int], None],
) -> Scan:
    """Run pass 1 over every frame; `on_frame(i)` is called after frame i.

    Scene cuts are looked for with or without a pitch model: they also reset the tracker and
    split the track ids and the ball trajectory.
    """
    tracker = components.tracker_factory(fps)
    ids = _ShotIds()
    margin = cfg.pitch.horizon_margin_rel
    records: list[FrameRecord] = []
    homography: HomographyTracker | None = None
    size = (0, 0)
    prev: NDArray[np.uint8] | None = None
    for i, frame in enumerate(iter_frames(video, cfg.processing_height)):
        if homography is None:
            size = (int(frame.shape[1]), int(frame.shape[0]))
            homography = HomographyTracker(cfg.pitch, size, fps)
        cut = prev is not None and is_scene_cut(prev, frame, cfg.pitch.scene_cut_threshold)
        if cut:
            tracker.reset()
            ids.new_shot()
        dets = components.detector.detect(frame)
        tracks = tracker.update(dets).of_roles(*_PEOPLE)
        tracks = replace(tracks, track_ids=ids(tracks.track_ids))
        fh = LOST_HOMOGRAPHY
        if components.keypoints is not None:
            kp_xy, kp_conf = components.keypoints.detect(frame)
            fit = fit_homography(kp_xy, kp_conf, components.pitch, cfg.pitch)
            fh = homography.update(i / fps, fit, scene_cut=cut)
        records.append(
            FrameRecord(
                tracks=tracks,
                kit_colors=_kit_colors(frame, tracks, cfg.teams),
                foot_pitch=project_on_ground(fh, bottom_center(tracks.xyxy), size, margin),
                ball_candidates=ball_candidates(dets),
                homography=fh,
                scene_cut=cut,
            )
        )
        prev = frame
        on_frame(i)
    if not records:
        raise InvalidVideoError(f"no decodable frames in {video}")
    return Scan(records=tuple(records), frame_size=size)
