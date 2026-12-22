"""`analyze_clip`: two passes over the clip, with team fitting and post-processing between.

Pass 1 (progress 0-0.6) keeps small per-frame arrays only. Tracks that move to a person in
another kit are split right after it, so everything else sees only the split ids. Team fitting
(0.6-0.7) re-reads the clip up to the last sampled crop frame. Post-processing (0.7-0.75) works on
the stored arrays. Pass 2 (0.75-1.0) re-reads and draws every frame, then the documents are written.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import structlog

from futbol_eye.config import PipelineConfig
from futbol_eye.domain.artifacts import ArtifactName
from futbol_eye.domain.types import HomographyStatus
from futbol_eye.io.video import probe
from futbol_eye.pipeline.analysis import build_series, fit_teams, post_process
from futbol_eye.pipeline.outputs import radar_doc, render_video, stats_doc, write_heatmap
from futbol_eye.pipeline.scan import scan_clip
from futbol_eye.pipeline.split import split_switched_tracks
from futbol_eye.pipeline.types import ClipResult, PipelineComponents, pitch_model
from futbol_eye.render.palette import team_colors
from futbol_eye.render.schemas import ClipInfo

_log = structlog.get_logger(__name__)

_PASS1_END = 0.6
_TEAMS_END = 0.7
_POST_END = 0.75
_DONE = 1.0


class _Progress:
    """Forwards progress clamped to [0, 1] and never lower than the last value sent."""

    def __init__(self, callback: Callable[[float], None]) -> None:
        self._callback = callback
        self._last = 0.0

    def __call__(self, value: float) -> None:
        self._last = min(_DONE, max(self._last, value))
        self._callback(self._last)

    def span(self, start: float, end: float) -> Callable[[float], None]:
        """Callback mapping a stage fraction in [0, 1] onto [start, end]."""
        return lambda frac: self(start + (end - start) * min(1.0, max(0.0, frac)))


def _check_pitch(components: PipelineComponents, cfg: PipelineConfig) -> None:
    expected = pitch_model(cfg.pitch)
    if components.pitch != expected:
        raise ValueError(
            f"components.pitch {components.pitch} does not match cfg.pitch "
            f"({expected.length_m} x {expected.width_m} m)"
        )


def analyze_clip(
    video: Path,
    out_dir: Path,
    components: PipelineComponents,
    cfg: PipelineConfig,
    progress: Callable[[float], None] = lambda _: None,
) -> ClipResult:
    """Analyse one clip and write `annotated.mp4` and `stats.json`.

    With a pitch model (`components.keypoints`) it also writes `radar.json` and `heatmap.png`,
    even when no frame gets a homography. Without one it removes files of those two names left in
    `out_dir` by an earlier run, as they would not match the new `stats.json`.

    `out_dir` is created if missing. On failure the artifacts written so far are left in
    `out_dir`; removing them is the caller's job.
    """
    start = time.perf_counter()
    _check_pitch(components, cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    info = probe(video)
    fps = info.fps
    report = _Progress(progress)

    pass1 = report.span(0.0, _PASS1_END)
    scan = scan_clip(video, components, cfg, fps, lambda i: pass1((i + 1) / info.n_frames))
    scan = split_switched_tracks(scan, fps, cfg)
    report(_PASS1_END)
    n = len(scan.records)

    series = build_series(scan)
    fit = fit_teams(video, scan, series, components, cfg, fps, report.span(_PASS1_END, _TEAMS_END))
    report(_TEAMS_END)

    colors = team_colors(fit.kits, cfg.render)
    analysis = post_process(scan, fit.roles, fit.teams, colors, series, fps, cfg)
    report(_POST_END)

    annotated = out_dir / ArtifactName.ANNOTATED.value
    pass2 = report.span(_POST_END, _DONE)
    render_video(video, annotated, scan, analysis, cfg, fps, lambda i: pass2((i + 1) / n))

    radar: Path | None = None
    heatmap: Path | None = None
    share: float | None = None
    if components.keypoints is not None:
        radar = out_dir / ArtifactName.RADAR.value
        radar.write_text(radar_doc(scan, analysis, components.pitch, fps).model_dump_json())
        heatmap = out_dir / ArtifactName.HEATMAP.value
        write_heatmap(heatmap, analysis, components.pitch, cfg)
        reliable = sum(r.homography.status is HomographyStatus.RELIABLE for r in scan.records)
        share = reliable / n
    else:
        for name in (ArtifactName.RADAR, ArtifactName.HEATMAP):
            (out_dir / name.value).unlink(missing_ok=True)

    clip = ClipInfo(duration_s=n / fps, fps=fps, width=info.width, height=info.height)
    seconds = time.perf_counter() - start
    stats = out_dir / ArtifactName.STATS.value
    stats.write_text(
        stats_doc(analysis, clip, components.model_revisions, seconds).model_dump_json()
    )
    report(_DONE)
    _log.info(
        "clip_analyzed",
        frames=n,
        tracks=len(series),
        **({} if share is None else {"reliable_homography_share": share}),
        seconds=round(seconds, 3),
        ball_frames=int(np.isfinite(analysis.ball.image_xy).all(axis=1).sum()),
    )
    return ClipResult(
        annotated=annotated,
        radar=radar,
        stats=stats,
        heatmap=heatmap,
        processing_seconds=seconds,
        reliable_homography_share=share,
    )
