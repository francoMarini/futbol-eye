"""ByteTrack adapter over the ``trackers`` package (``ml`` extra)."""

import numpy as np
import supervision as sv
from trackers import ByteTrackTracker

from futbol_eye.config import TrackingConfig
from futbol_eye.domain.timing import check_fps, frames_for
from futbol_eye.domain.types import Detections, Role, Tracks
from futbol_eye.tracking.protocols import Tracker

TRACKED_ROLES: tuple[Role, ...] = (Role.PLAYER, Role.GOALKEEPER, Role.REFEREE)

# `ByteTrackTracker.lost_track_buffer` is counted in frames at this reference rate and the
# tracker rescales it by `frame_rate / 30` itself.
_TRACKER_REFERENCE_FPS = 30.0
# The tracker marks a box that is not (yet) a confirmed track with this id.
_UNCONFIRMED_ID = -1


class ByteTrackAdapter(Tracker):
    def __init__(self, cfg: TrackingConfig, fps: float) -> None:
        check_fps(fps)
        self._cfg = cfg
        self._fps = fps
        self._tracker = self._new_tracker()

    def _new_tracker(self) -> ByteTrackTracker:
        return ByteTrackTracker(
            lost_track_buffer=frames_for(
                self._cfg.lost_track_buffer_s, _TRACKER_REFERENCE_FPS, mode="round"
            ),
            frame_rate=self._fps,
            track_activation_threshold=self._cfg.track_activation_threshold,
            minimum_consecutive_frames=self._cfg.minimum_consecutive_frames,
            minimum_iou_threshold=self._cfg.minimum_iou_threshold,
            high_conf_det_threshold=self._cfg.high_conf_det_threshold,
        )

    def update(self, dets: Detections) -> Tracks:
        keep = np.array([r in TRACKED_ROLES for r in dets.roles], dtype=np.bool_)
        people = dets.filter(keep)
        # The role travels through the tracker as an index in `class_id`, since the tracker
        # may reorder or drop boxes.
        class_id = np.array([TRACKED_ROLES.index(r) for r in people.roles], dtype=np.int64)
        result = self._tracker.update(
            sv.Detections(xyxy=people.xyxy, confidence=people.confidence, class_id=class_id)
        )
        if len(result) == 0 or result.tracker_id is None or result.class_id is None:
            return Tracks.empty()
        confirmed = result.tracker_id != _UNCONFIRMED_ID
        return Tracks(
            xyxy=result.xyxy[confirmed].astype(np.float64),
            confidence=_confidence(result)[confirmed],
            roles=tuple(TRACKED_ROLES[int(c)] for c in result.class_id[confirmed]),
            track_ids=result.tracker_id[confirmed].astype(np.int64),
        )

    def reset(self) -> None:
        # `ByteTrackTracker.reset()` clears tracks and the id counter; a fresh instance would
        # work equally, but the library's own reset keeps its timing state in step.
        self._tracker.reset()


def _confidence(result: sv.Detections) -> np.ndarray:
    if result.confidence is None:
        return np.ones(len(result), dtype=np.float64)
    return result.confidence.astype(np.float64)
