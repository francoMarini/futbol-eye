"""Pass 2 and the output documents: annotated video, radar, stats and heatmap."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from futbol_eye import __version__
from futbol_eye.ball.recovery import BallTrack
from futbol_eye.config import PipelineConfig
from futbol_eye.domain.timing import frames_for
from futbol_eye.domain.types import FloatArray, Role, Tracks
from futbol_eye.io.video import iter_frames
from futbol_eye.metrics.heatmap import team_heatmap
from futbol_eye.pipeline.analysis import Analysis
from futbol_eye.pipeline.scan import Scan
from futbol_eye.pitch.model import PitchModel
from futbol_eye.render.annotate import draw_frame
from futbol_eye.render.encode import H264Writer
from futbol_eye.render.heatmap_png import write_heatmap_png
from futbol_eye.render.schemas import (
    ClipInfo,
    ModelsInfo,
    PitchSize,
    Polygon,
    RadarBall,
    RadarDoc,
    RadarFrame,
    RadarPlayer,
    StatsDoc,
)


def ball_trail(
    ball: BallTrack, breaks: NDArray[np.bool_], i: int, length: int
) -> tuple[FloatArray, NDArray[np.bool_]]:
    """Ball image positions and interpolated flags of the trail ending at frame `i`.

    The trail covers at most `length` frames and starts no earlier than the last scene cut, so
    it never joins two shots.
    """
    start = max(0, i - length + 1)
    cuts = np.flatnonzero(breaks[start + 1 : i + 1])
    if len(cuts):
        start += int(cuts[-1]) + 1
    return ball.image_xy[start : i + 1], ball.interpolated[start : i + 1]


def _with_track_roles(tracks: Tracks, roles: Mapping[int, Role]) -> Tracks:
    """`tracks` with each box's role replaced by its track's majority role (no flicker)."""
    return replace(tracks, roles=tuple(roles[int(tid)] for tid in tracks.track_ids))


def render_video(  # noqa: PLR0913, PLR0917 - one argument per input of the stage
    video: Path,
    path: Path,
    scan: Scan,
    analysis: Analysis,
    cfg: PipelineConfig,
    fps: float,
    on_frame: Callable[[int], None],
) -> None:
    """Re-read the clip, draw every frame and encode it to H.264 at `path`.

    Boxes are coloured by the track's majority role, so a one-frame role flip never
    changes a player's colour.
    """
    n = len(scan.records)
    breaks = scan.breaks
    trail_frames = max(1, frames_for(cfg.render.trail_length_s, fps, mode="round"))
    counts: Counter[int] = Counter()
    written = 0
    with H264Writer(path, fps, scan.frame_size) as writer:
        for i, frame in enumerate(iter_frames(video, cfg.processing_height)):
            if i >= n:
                break
            team = analysis.possession[i]
            if team is not None:
                counts[team] += 1
            total = sum(counts.values())
            shares = {t: c / total for t, c in counts.items()} if total else {}
            trail, flags = ball_trail(analysis.ball, breaks, i, trail_frames)
            writer.write(
                draw_frame(
                    frame,
                    _with_track_roles(scan.records[i].tracks, analysis.roles),
                    analysis.teams,
                    analysis.speeds[i],
                    trail,
                    flags,
                    shares,
                    cfg.render,
                )
            )
            written += 1
            on_frame(i)
    if written != n:
        raise RuntimeError(f"pass 2 decoded {written} frames of {video}, pass 1 decoded {n}")


def _finite(xy: FloatArray) -> bool:
    return bool(np.isfinite(xy).all())


def _polygon(poly: FloatArray | None) -> Polygon | None:
    """The camera polygon as four (x, y) tuples, or None when absent or not finite."""
    if poly is None or not _finite(poly):
        return None
    p = [(float(x), float(y)) for x, y in poly]
    return (p[0], p[1], p[2], p[3])


def radar_doc(scan: Scan, analysis: Analysis, pitch: PitchModel, fps: float) -> RadarDoc:
    """The radar document; each player carries its track's majority role and team."""
    frames: list[RadarFrame] = []
    for i, rec in enumerate(scan.records):
        roles = [analysis.roles[int(tid)] for tid in rec.tracks.track_ids]
        players = [
            RadarPlayer(
                id=int(tid),
                team=None if role is Role.REFEREE else analysis.teams.get(int(tid)),
                role=role,
                x=float(rec.foot_pitch[k, 0]),
                y=float(rec.foot_pitch[k, 1]),
            )
            for k, (tid, role) in enumerate(zip(rec.tracks.track_ids, roles, strict=True))
            if _finite(rec.foot_pitch[k])
        ]
        ball_xy = analysis.ball.pitch_xy[i]
        ball = (
            RadarBall(
                x=float(ball_xy[0]),
                y=float(ball_xy[1]),
                interpolated=bool(analysis.ball.interpolated[i]),
            )
            if _finite(ball_xy)
            else None
        )
        frames.append(
            RadarFrame(
                t=i / fps,
                status=rec.homography.status,
                camera_polygon=_polygon(rec.homography.camera_polygon_m),
                players=players,
                ball=ball,
            )
        )
    return RadarDoc(
        fps=fps, pitch=PitchSize(length_m=pitch.length_m, width_m=pitch.width_m), frames=frames
    )


def team_heatmaps(
    analysis: Analysis, pitch: PitchModel, cfg: PipelineConfig
) -> dict[int, FloatArray]:
    """One heatmap per team from reliable pitch positions only; empty teams get zeros."""
    points: dict[int, list[FloatArray]] = {t: [] for t in range(cfg.teams.n_teams)}
    for tid, s in analysis.series.items():
        team = analysis.teams.get(tid)
        if team is None or team not in points:
            continue
        points[team].append(s.pitch_xy[s.reliable])
    return {
        team: team_heatmap(np.concatenate(pts) if pts else np.zeros((0, 2)), pitch, cfg.metrics)
        for team, pts in points.items()
    }


def write_heatmap(path: Path, analysis: Analysis, pitch: PitchModel, cfg: PipelineConfig) -> None:
    write_heatmap_png(team_heatmaps(analysis, pitch, cfg), pitch, path)


def stats_doc(
    analysis: Analysis,
    clip: ClipInfo,
    model_revisions: Mapping[str, str],
    processing_seconds: float,
) -> StatsDoc:
    return StatsDoc.from_clip_stats(
        analysis.stats,
        clip=clip,
        models=ModelsInfo.model_validate(dict(model_revisions)),
        pipeline_version=__version__,
        processing_seconds=processing_seconds,
    )
