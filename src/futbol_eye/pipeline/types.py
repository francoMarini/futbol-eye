"""Inputs and outputs of `analyze_clip`."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from futbol_eye.config import PitchConfig
from futbol_eye.detection.protocols import Detector
from futbol_eye.pitch.model import PitchModel
from futbol_eye.pitch.protocols import KeypointDetector
from futbol_eye.teams.protocols import Embedder, Reducer
from futbol_eye.tracking.protocols import Tracker

# Builds a fresh tracker for a clip of the given frame rate. The tracker converts its
# lost-track buffer from seconds to frames, so it cannot exist before the clip is probed.
TrackerFactory = Callable[[float], Tracker]


@dataclass(frozen=True)
class PipelineComponents:
    """The model-backed parts of the pipeline, behind their protocols.

    `model_revisions` names the weights in use, keyed `detector`, `pitch` and `siglip`; it is
    copied into `stats.json`. `keypoints` is None when the pitch model is off: `analyze_clip` then
    does no homography work and leaves out the outputs that need it. `pitch` is only the pitch
    dimensions, so it is always set.
    """

    detector: Detector
    tracker_factory: TrackerFactory
    keypoints: KeypointDetector | None
    embedder: Embedder
    reducer: Reducer
    pitch: PitchModel
    model_revisions: dict[str, str]


@dataclass(frozen=True)
class ClipResult:
    """`radar`, `heatmap` and `reliable_homography_share` are None when the pitch model is off."""

    annotated: Path
    radar: Path | None
    stats: Path
    heatmap: Path | None
    processing_seconds: float
    reliable_homography_share: float | None


def pitch_model(cfg: PitchConfig) -> PitchModel:
    """The pitch model of the configured dimensions, the single source of pitch size."""
    return PitchModel(length_m=cfg.length_m, width_m=cfg.width_m)
