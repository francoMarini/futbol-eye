"""Tracker protocol: the pipeline depends on this, not on a tracking library."""

from typing import Protocol

from futbol_eye.domain.types import Detections, Tracks


class Tracker(Protocol):
    def update(self, dets: Detections) -> Tracks:
        """Associate one frame of detections with existing tracks.

        Only people (player, goalkeeper, referee) are tracked. The ball never appears in the
        result, and neither does a detection that has not yet become a confirmed track.
        """
        ...

    def reset(self) -> None:
        """Forget every track so the next ids start fresh. Called on scene cuts."""
        ...
