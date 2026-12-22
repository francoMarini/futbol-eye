"""Scripted stand-ins for the heavy pipeline components.

Each fake is driven per frame by a script indexed by the call count, so a test states exactly
what the detector, tracker or keypoint model "sees" in frame i, with no model weights.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray

from futbol_eye.domain.types import Detections, FloatArray, Tracks
from futbol_eye.pitch.homography import project
from futbol_eye.pitch.model import NUM_KEYPOINTS, PitchModel


class FakeDetector:
    """Returns `script(i)` for the i-th frame it is called on."""

    def __init__(self, script: Callable[[int], Detections] | None = None) -> None:
        self._script = script or (lambda _: Detections.empty())
        self.calls = 0

    def detect(self, frame: NDArray[np.uint8]) -> Detections:
        out = self._script(self.calls)
        self.calls += 1
        return out


class FakeTracker:
    """Returns `script(i)` for the i-th update and records every reset (by frame index).

    It never forgets ids on reset, like a tracker whose id counter restarts: the pipeline must
    still keep the tracks on the two sides of a cut apart.
    """

    def __init__(self, script: Callable[[int], Tracks] | None = None) -> None:
        self._script = script or (lambda _: Tracks.empty())
        self.calls = 0
        self.resets: list[int] = []

    def update(self, dets: Detections) -> Tracks:
        out = self._script(self.calls)
        self.calls += 1
        return out

    def reset(self) -> None:
        self.resets.append(self.calls)


class FakeKeypointDetector:
    """Keypoints consistent with a fixed image -> pitch homography, all fully confident.

    `visible(i)` False makes frame i return no keypoints (all confidences 0).
    """

    def __init__(
        self,
        image_to_pitch: FloatArray,
        pitch: PitchModel,
        visible: Callable[[int], bool] | None = None,
    ) -> None:
        self._xy = project(np.linalg.inv(image_to_pitch), pitch.keypoints())
        self._visible = visible or (lambda _: True)
        self.calls = 0

    def detect(self, frame: NDArray[np.uint8]) -> tuple[FloatArray, FloatArray]:
        seen = self._visible(self.calls)
        self.calls += 1
        if not seen:
            return np.zeros((NUM_KEYPOINTS, 2)), np.zeros(NUM_KEYPOINTS)
        return self._xy.copy(), np.ones(NUM_KEYPOINTS)


class FakeEmbedder:
    """Embeds a crop as its mean BGR colour, so kit colour decides the team."""

    def __init__(self) -> None:
        self.batches: list[int] = []

    def embed(self, crops: Sequence[NDArray[np.uint8]]) -> FloatArray:
        self.batches.append(len(crops))
        if not crops:
            return np.zeros((0, 3))
        return np.array([c.reshape(-1, 3).mean(axis=0) for c in crops], dtype=np.float64)
