"""Names of the files the pipeline writes into a job directory.

Shared by the pipeline (which writes them) and the worker store (which serves them).
"""

from __future__ import annotations

from enum import StrEnum


class ArtifactName(StrEnum):
    """File names of the pipeline outputs inside a job directory.

    `RADAR` and `HEATMAP` are written only when the pitch model is on, so a finished job may
    lack them.
    """

    ANNOTATED = "annotated.mp4"
    RADAR = "radar.json"
    STATS = "stats.json"
    HEATMAP = "heatmap.png"
