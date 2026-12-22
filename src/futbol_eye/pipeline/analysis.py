"""Team fitting and post-processing: everything between the two passes over the video."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from futbol_eye.ball.path import choose_ball_path
from futbol_eye.ball.recovery import BallTrack, interpolate_gaps
from futbol_eye.config import PipelineConfig
from futbol_eye.domain.types import FloatArray, HomographyStatus, KitColor, Role, bottom_center
from futbol_eye.io.video import iter_frames
from futbol_eye.metrics.kinematics import TrackSeries, speeds_kmh
from futbol_eye.metrics.possession import PlayerSnapshot, PossessionTracker
from futbol_eye.metrics.summary import ClipStats, build_clip_stats
from futbol_eye.pipeline.scan import Scan, project_on_ground
from futbol_eye.pipeline.types import PipelineComponents
from futbol_eye.render.palette import TeamColors
from futbol_eye.teams.clustering import TeamClusterer
from futbol_eye.teams.crops import sample_crops_per_track, torso_crop
from futbol_eye.teams.goalkeepers import assign_goalkeepers
from futbol_eye.teams.kit_color import team_kit_colors
from futbol_eye.teams.roles import find_referees, teams_from_kits, track_roles

_TEAM_ROLES = (Role.PLAYER, Role.GOALKEEPER)


@dataclass(frozen=True, eq=False)
class Analysis:
    """Per-clip results needed by pass 2 and the output documents.

    `roles` and `teams` are those of `TeamFit`.
    `team_colors` are the BGR colours teams 0 and 1 are drawn in.
    `speeds[i]` maps track id to the shown speed (km/h) in frame i; hidden speeds are absent.
    `possession[i]` is the team in possession in frame i, None before anyone had the ball.
    `ball_owners[i]` is the track id of the player who has the ball in frame i, None when nobody
    is near it.
    """

    roles: dict[int, Role]
    teams: dict[int, int]
    team_colors: TeamColors
    series: dict[int, TrackSeries]
    speeds: list[dict[int, float]]
    ball: BallTrack
    possession: list[int | None]
    ball_owners: list[int | None]
    stats: ClipStats


def role_votes(scan: Scan) -> dict[int, Counter[Role]]:
    """How many frames each track was read as each role in."""
    votes: dict[int, Counter[Role]] = {}
    for rec in scan.records:
        for tid, role in zip(rec.tracks.track_ids, rec.tracks.roles, strict=True):
            votes.setdefault(int(tid), Counter())[role] += 1
    return votes


def kit_votes(scan: Scan) -> dict[int, Counter[KitColor]]:
    """How many boxes of each track were read in each shirt colour."""
    votes: dict[int, Counter[KitColor]] = {}
    for rec in scan.records:
        for tid, kit in zip(rec.tracks.track_ids, rec.kit_colors, strict=True):
            count = votes.setdefault(int(tid), Counter())
            if kit is not None:
                count[kit] += 1
    return votes


def build_series(scan: Scan) -> dict[int, TrackSeries]:
    """One `TrackSeries` per track id.

    `reliable` is True only where the frame's homography is RELIABLE (a HELD matrix is good
    enough to draw the radar, not to measure speed). `scene_cut` carries the cut signal of
    pass 1, so kinematics never smooths or differentiates across a cut.
    """
    width, height = scan.frame_size
    rows: dict[int, list[tuple[int, FloatArray, bool, bool, bool]]] = {}
    for i, rec in enumerate(scan.records):
        reliable = rec.homography.status is HomographyStatus.RELIABLE
        xyxy = rec.tracks.xyxy
        edge = (
            (xyxy[:, 0] <= 0) | (xyxy[:, 1] <= 0) | (xyxy[:, 2] >= width) | (xyxy[:, 3] >= height)
        )
        for k, tid in enumerate(rec.tracks.track_ids):
            rows.setdefault(int(tid), []).append(
                (i, rec.foot_pitch[k], reliable, bool(edge[k]), rec.scene_cut)
            )
    return {
        tid: TrackSeries(
            frames=np.array([r[0] for r in rs], dtype=np.int64),
            pitch_xy=np.array([r[1] for r in rs], dtype=np.float64),
            reliable=np.array([r[2] for r in rs], dtype=np.bool_),
            touches_edge=np.array([r[3] for r in rs], dtype=np.bool_),
            scene_cut=np.array([r[4] for r in rs], dtype=np.bool_),
        )
        for tid, rs in rows.items()
    }


def _collect_crops(
    video: Path,
    scan: Scan,
    sample: Mapping[int, list[int]],
    cfg: PipelineConfig,
    on_frame: Callable[[float], None],
) -> dict[int, list[NDArray[np.uint8]]]:
    """Torso crops of the sampled (track, frame) pairs, read in one pass that stops early."""
    wanted: dict[int, list[int]] = {}
    for tid, frames in sample.items():
        for f in frames:
            wanted.setdefault(f, []).append(tid)
    crops: dict[int, list[NDArray[np.uint8]]] = {tid: [] for tid in sample}
    if not wanted:
        return crops
    last = max(wanted)
    for i, frame in enumerate(iter_frames(video, cfg.processing_height)):
        for tid in wanted.get(i, ()):
            tracks = scan.records[i].tracks
            box = tracks.xyxy[int(np.flatnonzero(tracks.track_ids == tid)[0])]
            crops[tid].append(torso_crop(frame, box, inset_fraction=cfg.teams.torso_inset_fraction))
        on_frame((i + 1) / (last + 1))
        if i >= last:
            break
    return crops


def _mean_positions(
    scan: Scan, series: Mapping[int, TrackSeries], ids: list[int], *, pitch: bool
) -> dict[int, FloatArray]:
    """Mean reliable pitch position (pitch=True) or mean image foot point of each track."""
    out: dict[int, FloatArray] = {}
    for tid in ids:
        s = series[tid]
        if pitch:
            ok = s.reliable & np.isfinite(s.pitch_xy).all(axis=1)
            if ok.any():
                out[tid] = s.pitch_xy[ok].mean(axis=0)
            continue
        feet = [
            bottom_center(scan.records[f].tracks.xyxy)[scan.records[f].tracks.track_ids == tid][0]
            for f in s.frames
        ]
        out[tid] = np.mean(feet, axis=0)
    return out


@dataclass(frozen=True)
class TeamFit:
    """Role of every track, team of every player and goalkeeper track, kit colour of each team."""

    roles: dict[int, Role]
    teams: dict[int, int]
    kits: dict[int, KitColor]


def fit_teams(  # noqa: PLR0913, PLR0917 - one argument per input of the stage
    video: Path,
    scan: Scan,
    series: Mapping[int, TrackSeries],
    components: PipelineComponents,
    cfg: PipelineConfig,
    fps: float,
    on_progress: Callable[[float], None],
) -> TeamFit:
    """Decide the role and the team of every track.

    The role is the track's majority role, except for players that `find_referees` recovers as
    referees. That happens after the clustering and the kit vote, which it does not change, and
    before the goalkeepers' teams: like any referee, they count for no team there.

    Players are clustered from torso crops of sampled frames. Then `teams_from_kits` moves those
    who clearly wear the other team's kit, before the goalkeepers' teams, which depend on where
    each team's players are. Goalkeepers take the team whose players' pitch centroid is nearest,
    or image centroid when any goalkeeper or every player lacks a reliable pitch position. When no
    player has a team (no players, no usable crops, or all recovered as referees), goalkeepers get
    team 0, like every track of a degenerate clustering.
    The teams' kit colours come from the clustering and the players' crops alone; a team without a
    usable crop has none. `teams_from_kits` and `find_referees` look at the shirt colour of every
    box instead, read in pass 1.
    """
    votes = role_votes(scan)
    roles = track_roles(votes)
    players = {tid: series[tid].frames.tolist() for tid, r in roles.items() if r is Role.PLAYER}
    sample = sample_crops_per_track(players, cfg.teams.crops_per_track, cfg.teams.seed)
    crops = _collect_crops(video, scan, sample, cfg, on_progress)
    clusterer = TeamClusterer(
        components.embedder,
        components.reducer,
        cfg.teams.n_teams,
        cfg.teams.seed,
        degenerate_rtol=cfg.teams.degenerate_embedding_rtol,
    )
    teams = clusterer.fit_predict_tracks(crops)
    kits = team_kit_colors(crops, teams, cfg.teams)
    colors = kit_votes(scan)
    teams = teams_from_kits(teams, colors, kits, cfg.teams)
    recovered = find_referees(votes, colors, kits, fps, cfg.teams)
    teams = {tid: team for tid, team in teams.items() if tid not in recovered}
    keepers = [tid for tid, r in roles.items() if r is Role.GOALKEEPER]
    if keepers and not teams:
        # No player team to join (Review Focus 3): every track gets team 0.
        teams.update(dict.fromkeys(keepers, 0))
    elif keepers:
        teamed = sorted(teams)
        gk_m = _mean_positions(scan, series, keepers, pitch=True)
        pl_m = _mean_positions(scan, series, teamed, pitch=True)
        if len(gk_m) < len(keepers) or not pl_m:
            gk_m = _mean_positions(scan, series, keepers, pitch=False)
            pl_m = _mean_positions(scan, series, teamed, pitch=False)
        teams.update(assign_goalkeepers(gk_m, pl_m, teams))
    return TeamFit(roles=roles | dict.fromkeys(recovered, Role.REFEREE), teams=teams, kits=kits)


def recover_ball(scan: Scan, fps: float, cfg: PipelineConfig) -> BallTrack:
    """Most plausible ball path of each shot, short gaps filled.

    A gap is filled only inside one chain of the path: never across a scene cut, nor where the
    path broke and started again elsewhere.

    The pitch position is that of the chosen candidate, NaN without a homography.
    """
    records, breaks = scan.records, scan.breaks
    path = choose_ball_path(
        [r.ball_candidates for r in records], fps, math.hypot(*scan.frame_size), cfg.ball, breaks
    )
    margin = cfg.pitch.horizon_margin_rel
    pitch = np.concatenate(
        [
            project_on_ground(r.homography, xy[None, :], scan.frame_size, margin)
            for r, xy in zip(records, path.image_xy, strict=True)
        ]
    )
    chosen = BallTrack(
        image_xy=path.image_xy,
        pitch_xy=pitch,
        interpolated=np.zeros(len(records), dtype=np.bool_),
    )
    return interpolate_gaps(chosen, fps, cfg.ball, breaks | path.restarts)


def _possession(
    scan: Scan,
    ball: BallTrack,
    teams: Mapping[int, int],
    roles: Mapping[int, Role],
    cfg: PipelineConfig,
) -> tuple[list[int | None], list[int | None]]:
    """The team in possession and the track id of the ball's owner, one entry per frame."""
    tracker = PossessionTracker(cfg.metrics)
    in_possession: list[int | None] = []
    owners: list[int | None] = []
    for i, rec in enumerate(scan.records):
        feet = bottom_center(rec.tracks.xyxy)
        players = [
            PlayerSnapshot(
                track_id=int(tid),
                team=teams[int(tid)],
                pitch_xy=rec.foot_pitch[k] if np.isfinite(rec.foot_pitch[k]).all() else None,
                image_xy=feet[k],
                box_height_px=float(rec.tracks.xyxy[k, 3] - rec.tracks.xyxy[k, 1]),
            )
            for k, tid in enumerate(rec.tracks.track_ids)
            if int(tid) in teams
            and roles.get(int(tid)) in _TEAM_ROLES
            and rec.tracks.xyxy[k, 3] > rec.tracks.xyxy[k, 1]
        ]
        in_possession.append(tracker.update(ball.pitch_xy[i], ball.image_xy[i], players))
        owners.append(tracker.owner_id)
    return in_possession, owners


def post_process(  # noqa: PLR0913, PLR0917 - one argument per input of the stage
    scan: Scan,
    roles: dict[int, Role],
    teams: dict[int, int],
    team_colors: TeamColors,
    series: dict[int, TrackSeries],
    fps: float,
    cfg: PipelineConfig,
) -> Analysis:
    """Ball recovery, speeds, possession and the clip summary."""
    ball = recover_ball(scan, fps, cfg)
    speeds: list[dict[int, float]] = [{} for _ in scan.records]
    for tid, s in series.items():
        if roles[tid] not in _TEAM_ROLES:
            continue
        for frame, v in zip(s.frames, speeds_kmh(s, fps, cfg.metrics), strict=True):
            if math.isfinite(v):
                speeds[int(frame)][tid] = float(v)
    possession, ball_owners = _possession(scan, ball, teams, roles, cfg)
    stats = build_clip_stats(series, teams, roles, possession, fps, cfg.metrics)
    return Analysis(
        roles=roles,
        teams=teams,
        team_colors=team_colors,
        series=series,
        speeds=speeds,
        ball=ball,
        possession=possession,
        ball_owners=ball_owners,
        stats=stats,
    )
