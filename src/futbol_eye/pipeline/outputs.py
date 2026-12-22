"""Pass 2 and the output documents: annotated video, radar, stats and heatmap."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path

import numpy as np

from futbol_eye import __version__
from futbol_eye.config import PipelineConfig
from futbol_eye.domain.types import FloatArray, Role, Tracks
from futbol_eye.io.video import iter_frames
from futbol_eye.metrics.heatmap import team_heatmap
from futbol_eye.pipeline.analysis import Analysis
from futbol_eye.pipeline.scan import Scan
from futbol_eye.pitch.model import PitchModel
from futbol_eye.render.annotate import draw_frame
from futbol_eye.render.encode import H264Writer
from futbol_eye.render.heatmap_png import write_heatmap_png
from futbol_eye.render.palette import TeamColors, bgr_to_hex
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
            writer.write(
                draw_frame(
                    frame,
                    _with_track_roles(scan.records[i].tracks, analysis.roles),
                    analysis.teams,
                    analysis.speeds[i],
                    analysis.ball.image_xy[i],
                    bool(analysis.ball.interpolated[i]),
                    analysis.ball_owners[i],
                    shares,
                    analysis.team_colors,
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


def _hex_colors(colors: TeamColors) -> tuple[str, str]:
    first, second = colors
    return bgr_to_hex(first), bgr_to_hex(second)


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
        fps=fps,
        pitch=PitchSize(length_m=pitch.length_m, width_m=pitch.width_m),
        team_colors=_hex_colors(analysis.team_colors),
        frames=frames,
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
        team_colors=_hex_colors(analysis.team_colors),
        pipeline_version=__version__,
        processing_seconds=processing_seconds,
    )
