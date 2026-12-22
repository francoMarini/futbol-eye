"""End-to-end tests of `analyze_clip` on small synthetic clips with scripted fakes."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
import pytest
import structlog
from tests.unit.fakes import FakeDetector, FakeEmbedder, FakeKeypointDetector, FakeTracker

from futbol_eye.config import BgrColor, PipelineConfig, PitchConfig, RenderConfig
from futbol_eye.domain.artifacts import ArtifactName
from futbol_eye.domain.types import Detections, FloatArray, HomographyStatus, Role, Tracks
from futbol_eye.pipeline import (
    ClipResult,
    PipelineComponents,
    analysis,
    analyze_clip,
    outputs,
    pitch_model,
    scan,
)
from futbol_eye.pitch.protocols import KeypointDetector
from futbol_eye.render.palette import bgr_to_hex
from futbol_eye.render.schemas import RadarDoc, StatsDoc
from futbol_eye.teams.pca_reducer import PcaReducer

WIDTH, HEIGHT, FPS, N_FRAMES = 160, 96, 10.0, 30
GRASS = (40, 120, 40)
STAND = (210, 210, 210)
RED, BLUE, YELLOW, BLACK = (0, 0, 200), (200, 0, 0), (0, 220, 220), (10, 10, 10)
BOX_W, BOX_H = 10, 20
# The frame spans the whole pitch: x * 105/160, y * 68/96 metres.
H_FULL: FloatArray = np.diag([105.0 / WIDTH, 68.0 / HEIGHT, 1.0])
# The horizon is the image row 16 (w = (y - 16) / 64): rows above it map behind the camera.
H_HORIZON: FloatArray = np.array(
    [
        [0.5, 52.5 / 64, -52.5 * 16 / 64 - 40.0],
        [0.0, 70.0 / 64, -70.0 * 16 / 64 - 2.0],
        [0.0, 1.0 / 64, -16.0 / 64],
    ]
)
REVISIONS = {"detector": "det@abc", "pitch": "pitch@def", "siglip": "siglip@123"}


@dataclass(frozen=True)
class Person:
    track_id: int
    role: Role
    color: tuple[int, int, int]
    x0: float
    y0: float
    vx: float = 1.0

    def box(self, i: int) -> list[float]:
        x = self.x0 + self.vx * i
        return [x, self.y0, x + BOX_W, self.y0 + BOX_H]


# Two red players, two blue players, a goalkeeper near the red side and a referee.
PEOPLE = (
    Person(1, Role.PLAYER, RED, 20, 50),
    Person(2, Role.PLAYER, RED, 30, 20),
    Person(3, Role.PLAYER, BLUE, 100, 50),
    Person(4, Role.PLAYER, BLUE, 110, 20),
    Person(5, Role.GOALKEEPER, YELLOW, 5, 35, vx=0.0),
    Person(6, Role.REFEREE, BLACK, 70, 35),
)


def _ball_xy(i: int) -> tuple[float, float]:
    """The ball sits at player 1's feet."""
    return 25.0 + i, 68.0


def _write_clip(  # noqa: PLR0913 - test helper, every knob is a keyword
    path: Path,
    *,
    people: Sequence[Person] = PEOPLE,
    ball: Callable[[int], tuple[float, float] | None] | None = _ball_xy,
    background: Callable[[int], tuple[int, int, int]] = lambda _: GRASS,
    n_frames: int = N_FRAMES,
    repaint: Callable[[int, Person], tuple[int, int, int]] = lambda _, p: p.color,
) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), FPS, (WIDTH, HEIGHT))
    assert writer.isOpened()
    try:
        for i in range(n_frames):
            frame = np.full((HEIGHT, WIDTH, 3), background(i), dtype=np.uint8)
            for p in people:
                x1, y1, x2, y2 = (round(v) for v in p.box(i))
                cv2.rectangle(frame, (x1, y1), (x2 - 1, y2 - 1), repaint(i, p), -1)
            xy = ball(i) if ball is not None else None
            if xy is not None:
                cv2.circle(frame, (round(xy[0]), round(xy[1])), 2, (255, 255, 255), -1)
            writer.write(frame)
    finally:
        writer.release()
    return path


def _tracks_script(
    people: Sequence[Person], id_shift: Callable[[int], int] = lambda _: 0
) -> Callable[[int], Tracks]:
    def script(i: int) -> Tracks:
        if not people:
            return Tracks.empty()
        return Tracks(
            xyxy=np.array([p.box(i) for p in people]),
            confidence=np.full(len(people), 0.9),
            roles=tuple(p.role for p in people),
            track_ids=np.array([p.track_id + id_shift(i) for p in people]),
        )

    return script


def _ball_script(
    ball: Callable[[int], tuple[float, float] | None] | None,
) -> Callable[[int], Detections]:
    def script(i: int) -> Detections:
        xy = ball(i) if ball is not None else None
        if xy is None:
            return Detections.empty()
        x, y = xy
        return Detections(
            xyxy=np.array([[x - 2, y - 2, x + 2, y + 2]]),
            confidence=np.array([0.8]),
            roles=(Role.BALL,),
        )

    return script


def _components(  # noqa: PLR0913 - test helper, every knob is a keyword
    *,
    people: Sequence[Person] = PEOPLE,
    ball: Callable[[int], tuple[float, float] | None] | None = _ball_xy,
    keypoints: KeypointDetector | None = None,
    tracker: FakeTracker | None = None,
    detector: FakeDetector | None = None,
    pitch_cfg: PitchConfig | None = None,
) -> PipelineComponents:
    pitch = pitch_model(pitch_cfg or PitchConfig())
    fake_tracker = tracker or FakeTracker(_tracks_script(people))
    return PipelineComponents(
        detector=detector or FakeDetector(_ball_script(ball)),
        tracker_factory=lambda _fps: fake_tracker,
        keypoints=keypoints or FakeKeypointDetector(H_FULL, pitch),
        embedder=FakeEmbedder(),
        reducer=PcaReducer(n_components=3, seed=0),
        pitch=pitch,
        model_revisions=dict(REVISIONS),
    )


@pytest.fixture
def fake_ffmpeg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An `ffmpeg` on PATH that stores the raw BGR frames it receives in the output file."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    exe = bin_dir / "ffmpeg"
    exe.write_text('#!/bin/sh\nfor last; do :; done\ncat > "$last"\n')
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv(
        "PATH", os.pathsep.join([str(bin_dir), "/bin", "/usr/bin", "/usr/sbin", "/sbin"])
    )


def _run(
    tmp_path: Path,
    components: PipelineComponents,
    *,
    clip: Path | None = None,
    cfg: PipelineConfig | None = None,
    progress: Callable[[float], None] = lambda _: None,
) -> ClipResult:
    video = clip or _write_clip(tmp_path / "clip.avi")
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    return analyze_clip(video, out, components, cfg or PipelineConfig(), progress)


@dataclass(frozen=True)
class _DrawCall:
    roles: dict[int, Role]
    speeds: dict[int, float]
    ball_xy: tuple[float, float]
    interpolated: bool
    owner_id: int | None


def _spy_draw_frame(monkeypatch: pytest.MonkeyPatch) -> list[_DrawCall]:
    """Record the per-frame values that pass 2 hands to `draw_frame`."""
    calls: list[_DrawCall] = []
    real = outputs.draw_frame

    def spy(  # noqa: PLR0913, PLR0917 - mirrors `draw_frame`
        frame: np.ndarray,
        tracks: Tracks,
        teams: object,
        speeds_kmh: dict[int, float],
        ball_xy: np.ndarray,
        ball_interpolated: bool,
        owner_id: int | None,
        *rest: object,
    ) -> np.ndarray:
        calls.append(
            _DrawCall(
                roles=dict(zip(tracks.track_ids.tolist(), tracks.roles, strict=True)),
                speeds=dict(speeds_kmh),
                ball_xy=(float(ball_xy[0]), float(ball_xy[1])),
                interpolated=ball_interpolated,
                owner_id=owner_id,
            )
        )
        return real(  # type: ignore[call-arg]
            frame,
            tracks,
            teams,  # type: ignore[arg-type]
            speeds_kmh,
            ball_xy,
            ball_interpolated,
            owner_id,
            *rest,  # type: ignore[arg-type]
        )

    monkeypatch.setattr(outputs, "draw_frame", spy)
    return calls


def _radar(result: ClipResult) -> RadarDoc:
    assert result.radar is not None
    return RadarDoc.model_validate_json(result.radar.read_text())


def _stats(result: ClipResult) -> StatsDoc:
    return StatsDoc.model_validate_json(result.stats.read_text())


@pytest.mark.usefixtures("fake_ffmpeg")
def test_analysis_with_pitch_writes_all_artifacts(tmp_path: Path) -> None:
    result = _run(tmp_path, _components())

    for path in (result.annotated, result.radar, result.stats, result.heatmap):
        assert path is not None
        assert path.is_file()
        assert path.parent == tmp_path / "out"
    # The fake ffmpeg keeps the raw frames: one full BGR frame per input frame.
    assert result.annotated.stat().st_size == N_FRAMES * WIDTH * HEIGHT * 3
    assert cv2.imread(str(result.heatmap)) is not None

    radar = _radar(result)
    assert len(radar.frames) == N_FRAMES
    assert radar.fps == FPS
    assert (radar.pitch.length_m, radar.pitch.width_m) == (105.0, 68.0)
    assert all(f.status is HomographyStatus.RELIABLE for f in radar.frames)
    assert {p.id for p in radar.frames[0].players} == {1, 2, 3, 4, 5, 6}
    assert all(f.ball is not None for f in radar.frames)

    stats = _stats(result)
    assert stats.clip.fps == FPS
    assert stats.clip.duration_s == pytest.approx(3.0)
    assert (stats.clip.width, stats.clip.height) == (WIDTH, HEIGHT)
    assert stats.models.model_dump() == REVISIONS
    teams = {t.track_id: t.team for t in stats.tracks}
    assert set(teams) == {1, 2, 3, 4, 5}  # the referee gets no row
    assert teams[1] == teams[2] == teams[5] != teams[3] == teams[4]
    assert stats.possession == {teams[1]: 1.0}
    speeds = [t.max_speed_kmh for t in stats.tracks if t.track_id != 5]
    # 1 px per frame at 10 fps is 105/160 m * 10 /s = 23.6 km/h.
    assert all(s == pytest.approx(23.625, rel=0.02) for s in speeds)
    assert result.processing_seconds > 0
    assert stats.processing_seconds == pytest.approx(result.processing_seconds, abs=0.5)
    assert result.reliable_homography_share == 1.0


@pytest.mark.usefixtures("fake_ffmpeg")
def test_progress_monotonic_ends_at_one(tmp_path: Path) -> None:
    seen: list[float] = []
    _run(tmp_path, _components(), progress=seen.append)
    assert seen
    assert all(0.0 <= v <= 1.0 for v in seen)
    assert seen == sorted(seen)
    assert seen[-1] == 1.0
    # Every stage reports: pass 1 ends at 0.6, team fitting at 0.7, post-processing at 0.75.
    for mark in (0.6, 0.7, 0.75):
        assert any(v == pytest.approx(mark) for v in seen)


@pytest.mark.usefixtures("fake_ffmpeg")
def test_role_flicker_keeps_majority_role_and_team(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    flip = 7
    base = _tracks_script(PEOPLE)

    def script(i: int) -> Tracks:
        tracks = base(i)
        if i != flip:
            return tracks
        roles = tuple(
            Role.REFEREE if t == 1 else r
            for t, r in zip(tracks.track_ids, tracks.roles, strict=True)
        )
        return replace(tracks, roles=roles)

    calls = _spy_draw_frame(monkeypatch)
    result = _run(tmp_path, _components(tracker=FakeTracker(script)))

    frames = _radar(result).frames
    player = {p.id: p for p in frames[flip].players}[1]
    assert player.role is Role.PLAYER
    assert player.team is not None
    assert player.team == {p.id: p for p in frames[0].players}[1].team
    assert len(calls) == N_FRAMES
    assert calls[flip].roles[1] is Role.PLAYER
    assert calls[flip].roles[6] is Role.REFEREE


def _with_referee_votes(people: Sequence[Person], track_id: int, every: int) -> FakeTracker:
    """A tracker that reads `track_id` as a referee in one frame out of `every`."""
    base = _tracks_script(people)

    def script(i: int) -> Tracks:
        tracks = base(i)
        if i % every:
            return tracks
        ids = tracks.track_ids.tolist()
        roles = (
            Role.REFEREE if t == track_id else r for t, r in zip(ids, tracks.roles, strict=True)
        )
        return replace(tracks, roles=tuple(roles))

    return FakeTracker(script)


@pytest.mark.usefixtures("fake_ffmpeg")
def test_recovered_referee_is_a_referee_in_every_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The referee is read as a player in 4 frames of 5, and the ball stays at his feet.
    people = [replace(p, role=Role.PLAYER) if p.track_id == 6 else p for p in PEOPLE]

    def ball(i: int) -> tuple[float, float]:
        return 75.0 + i, 53.0

    clip = _write_clip(tmp_path / "referee.avi", people=people, ball=ball)
    plain = _run(tmp_path, _components(people=people, ball=ball), clip=clip)
    before = {t.track_id: t.team for t in _stats(plain).tracks}
    assert before[6] is not None  # without a referee frame the odd shirt is not enough
    assert _stats(plain).possession == {before[6]: 1.0}

    calls = _spy_draw_frame(monkeypatch)
    tracker = _with_referee_votes(people, 6, every=5)
    result = _run(tmp_path, _components(people=people, ball=ball, tracker=tracker), clip=clip)

    stats = _stats(result)
    after = {t.track_id: t.team for t in stats.tracks}
    assert after == {tid: team for tid, team in before.items() if tid != 6}
    assert stats.possession == {}
    assert stats.team_colors == _stats(plain).team_colors
    for frame in _radar(result).frames:
        person = {p.id: p for p in frame.players}[6]
        assert (person.role, person.team) == (Role.REFEREE, None)
    assert len(calls) == N_FRAMES
    assert all(c.roles[6] is Role.REFEREE and c.owner_id is None for c in calls)
    assert all(6 not in c.speeds for c in calls)
    # The fake ffmpeg stores raw frames: the left edge of the box is in the referee colour.
    raw = np.fromfile(result.annotated, dtype=np.uint8).reshape(-1, HEIGHT, WIDTH, 3)
    assert (raw[0, 45, 70] == RenderConfig().referee_color_bgr).all()


# Standing still, with the goalkeeper nearer to the red players and the referee behind them.
STILL = (
    Person(1, Role.PLAYER, RED, 20, 50, vx=0.0),
    Person(2, Role.PLAYER, RED, 30, 20, vx=0.0),
    Person(3, Role.PLAYER, BLUE, 100, 50, vx=0.0),
    Person(4, Role.PLAYER, BLUE, 110, 20, vx=0.0),
    Person(5, Role.GOALKEEPER, YELLOW, 50, 35, vx=0.0),
    Person(6, Role.REFEREE, BLACK, 0, 35, vx=0.0),
)


@pytest.mark.usefixtures("fake_ffmpeg")
@pytest.mark.parametrize("pitch", [True, False])
def test_recovered_referee_counts_for_no_team_like_a_majority_referee(
    tmp_path: Path, pitch: bool
) -> None:
    clip = _write_clip(tmp_path / "still.avi", people=STILL)
    misread = [replace(p, role=Role.PLAYER) if p.track_id == 6 else p for p in STILL]
    trackers = {
        "majority": FakeTracker(_tracks_script(STILL)),
        "recovered": _with_referee_votes(misread, 6, every=5),
    }
    heatmaps: dict[str, bytes] = {}
    for name, tracker in trackers.items():
        components = _components(tracker=tracker)
        if not pitch:
            components = replace(components, keypoints=None)
        result = _run(tmp_path, components, clip=clip)
        teams = {t.track_id: t.team for t in _stats(result).tracks}
        assert set(teams) == {1, 2, 3, 4, 5}, name
        assert teams[1] == teams[2] == teams[5] != teams[3] == teams[4], name
        if result.heatmap is not None:
            heatmaps[name] = result.heatmap.read_bytes()
    assert len(heatmaps) == (2 if pitch else 0)
    # The heatmaps are drawn from the teams alone, without looking at the roles.
    assert heatmaps.get("recovered") == heatmaps.get("majority")


@pytest.mark.usefixtures("fake_ffmpeg")
def test_goalkeeper_gets_team_zero_when_every_player_is_recovered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(analysis, "find_referees", lambda *_: {1, 2, 3, 4})
    clip = _write_clip(tmp_path / "still.avi", people=STILL)
    result = _run(tmp_path, _components(people=STILL), clip=clip)
    assert [(t.track_id, t.team) for t in _stats(result).tracks] == [(5, 0)]


@pytest.mark.usefixtures("fake_ffmpeg")
def test_player_in_the_kit_of_a_majority_referee_is_a_referee(tmp_path: Path) -> None:
    second = Person(7, Role.PLAYER, BLACK, 60, 5)
    people = (*PEOPLE, second)
    clip = _write_clip(tmp_path / "two.avi", people=people)
    components = _components(people=people)
    result = _run(tmp_path, components, clip=clip)

    assert {t.track_id for t in _stats(result).tracks} == {1, 2, 3, 4, 5}
    # Only the crops of the five player tracks are clustered, not those of the referee.
    assert isinstance(components.embedder, FakeEmbedder)
    assert components.embedder.batches == [5 * PipelineConfig().teams.crops_per_track]


@pytest.mark.usefixtures("fake_ffmpeg")
def test_every_frame_of_a_track_counts_for_its_kit_colour(tmp_path: Path) -> None:
    # The referee's shirt is black in all but the five frames whose crops are sampled for teams.
    people = [replace(p, role=Role.PLAYER) if p.track_id == 6 else p for p in PEOPLE]
    sampled = {0, 7, 14, 21, 29}
    clip = _write_clip(
        tmp_path / "covered.avi",
        people=people,
        repaint=lambda i, p: BLUE if p.track_id == 6 and i in sampled else p.color,
    )
    tracker = _with_referee_votes(people, 6, every=5)
    result = _run(tmp_path, _components(people=people, tracker=tracker), clip=clip)
    assert {t.track_id for t in _stats(result).tracks} == {1, 2, 3, 4, 5}


@pytest.mark.usefixtures("fake_ffmpeg")
@pytest.mark.parametrize("pitch", [True, False])
def test_player_clustered_with_the_other_team_takes_the_team_of_his_shirt(
    tmp_path: Path, pitch: bool
) -> None:
    # Player 1 has the ball. He is red in all but the five frames whose crops are clustered.
    # The goalkeeper is nearest to the red players only if player 1 is one of them.
    people = (
        Person(1, Role.PLAYER, RED, 20, 50, vx=0.0),
        Person(2, Role.PLAYER, RED, 80, 20, vx=0.0),
        Person(3, Role.PLAYER, BLUE, 100, 50, vx=0.0),
        Person(4, Role.PLAYER, BLUE, 110, 20, vx=0.0),
        Person(5, Role.GOALKEEPER, YELLOW, 50, 35, vx=0.0),
    )
    sampled = {0, 7, 14, 21, 29}

    def ball(_: int) -> tuple[float, float]:
        return 25.0, 68.0

    clip = _write_clip(
        tmp_path / "clustered.avi",
        people=people,
        ball=ball,
        repaint=lambda i, p: BLUE if p.track_id == 1 and i in sampled else p.color,
    )
    components = _components(people=people, ball=ball)
    if not pitch:
        components = replace(components, keypoints=None)
    stats = _stats(_run(tmp_path, components, clip=clip))

    teams = {t.track_id: t.team for t in stats.tracks}
    assert teams[1] == teams[2] == teams[5] != teams[3] == teams[4]
    assert stats.possession == {teams[2]: 1.0}
    kits = RenderConfig().kit_colors_bgr
    assert stats.team_colors[teams[2]] == bgr_to_hex(kits.red)
    assert stats.team_colors[teams[3]] == bgr_to_hex(kits.blue)


@pytest.mark.usefixtures("fake_ffmpeg")
def test_referee_id_that_moves_to_a_player_is_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # From frame 15 id 6 is no longer on the referee but on blue player 3, who has the ball.
    moved, new_id = 15, 7
    base = _tracks_script(PEOPLE)

    def script(i: int) -> Tracks:
        tracks = base(i)
        if i < moved:
            return tracks
        tracks = tracks.filter(tracks.track_ids != 6)
        ids = np.where(tracks.track_ids == 3, 6, tracks.track_ids)
        return replace(tracks, track_ids=ids)

    def ball(i: int) -> tuple[float, float]:
        return 105.0 + i, 68.0

    calls = _spy_draw_frame(monkeypatch)
    clip = _write_clip(tmp_path / "moved.avi", ball=ball)
    result = _run(tmp_path, _components(ball=ball, tracker=FakeTracker(script)), clip=clip)

    frames = _radar(result).frames
    blue = {p.id: p.team for p in frames[0].players}[4]
    assert blue is not None
    for i, frame in enumerate(frames):
        people = {p.id: (p.role, p.team) for p in frame.players}
        if i < moved:
            assert people[6] == (Role.REFEREE, None)
            assert new_id not in people
        else:
            assert people[new_id] == (Role.PLAYER, blue)
            assert 6 not in people
    assert [c.owner_id for c in calls] == [3] * moved + [new_id] * (N_FRAMES - moved)
    assert [c.roles.get(6) for c in calls] == [Role.REFEREE] * moved + [None] * (N_FRAMES - moved)
    assert _stats(result).possession == {blue: 1.0}


def _hex(*colors: BgrColor) -> tuple[str, ...]:
    return tuple(bgr_to_hex(c) for c in colors)


@pytest.mark.usefixtures("fake_ffmpeg")
def test_teams_are_drawn_and_reported_in_their_shirt_colours(tmp_path: Path) -> None:
    white, yellow = (235, 235, 235), (0, 220, 220)
    people = [
        replace(p, color=white if p.color == RED else yellow) if p.role is Role.PLAYER else p
        for p in PEOPLE
    ]
    clip = _write_clip(tmp_path / "kits.avi", people=people)
    result = _run(tmp_path, _components(people=people), clip=clip)

    stats = _stats(result)
    team = {t.track_id: t.team for t in stats.tracks}
    kits = RenderConfig().kit_colors_bgr
    assert stats.team_colors[team[1]] == bgr_to_hex(kits.white)
    assert stats.team_colors[team[3]] == bgr_to_hex(kits.yellow)
    assert _radar(result).team_colors == stats.team_colors
    # The fake ffmpeg stores raw frames: only player 1's team ever has the ball, so its colour
    # fills the possession bar in the last row.
    raw = np.fromfile(result.annotated, dtype=np.uint8).reshape(-1, HEIGHT, WIDTH, 3)
    assert (raw[:, -1] == kits.white).all()


@pytest.mark.usefixtures("fake_ffmpeg")
def test_teams_in_the_same_shirt_colour_use_the_fallback_pair(tmp_path: Path) -> None:
    light, dark = (0, 0, 230), (0, 0, 120)  # two teams for the embedder, both red
    people = [
        replace(p, color=light if p.color == RED else dark) if p.role is Role.PLAYER else p
        for p in PEOPLE
    ]
    clip = _write_clip(tmp_path / "reds.avi", people=people)
    stats = _stats(_run(tmp_path, _components(people=people), clip=clip))
    assert {t.team for t in stats.tracks} == {0, 1}
    assert stats.team_colors == _hex(*RenderConfig().fallback_team_colors_bgr)


@pytest.mark.usefixtures("fake_ffmpeg")
def test_lone_goalkeeper_gets_team_zero(tmp_path: Path) -> None:
    people = (Person(5, Role.GOALKEEPER, YELLOW, 20, 50),)
    clip = _write_clip(tmp_path / "keeper.avi", people=people)
    result = _run(tmp_path, _components(people=people), clip=clip)

    stats = _stats(result)
    assert [(t.track_id, t.team) for t in stats.tracks] == [(5, 0)]
    assert stats.possession == {0: 1.0}
    # A goalkeeper's shirt says nothing about the team's colour.
    assert stats.team_colors == _hex(*RenderConfig().fallback_team_colors_bgr)
    assert all(p.team == 0 for f in _radar(result).frames for p in f.players)


@pytest.mark.usefixtures("fake_ffmpeg")
def test_analysis_without_pitch_writes_no_radar_or_heatmap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_fit(*_: object) -> None:
        raise AssertionError("no homography work without the pitch model")

    monkeypatch.setattr(scan, "fit_homography", no_fit)
    with structlog.testing.capture_logs() as logs:
        result = _run(tmp_path, replace(_components(), keypoints=None))

    assert result.radar is None
    assert result.heatmap is None
    assert result.reliable_homography_share is None
    assert {p.name for p in (tmp_path / "out").iterdir()} == {"annotated.mp4", "stats.json"}
    stats = _stats(result)
    teams = {t.track_id: t.team for t in stats.tracks}
    assert teams[1] == teams[2] == teams[5] != teams[3] == teams[4]
    assert all(t.max_speed_kmh is None and t.distance_m is None for t in stats.tracks)
    assert stats.possession == {teams[1]: 1.0}  # image-space rule: the ball is at player 1's feet
    (line,) = (e for e in logs if e["event"] == "clip_analyzed")
    assert "reliable_homography_share" not in line


@pytest.mark.usefixtures("fake_ffmpeg")
def test_analysis_without_pitch_removes_leftover_radar_and_heatmap(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    for name in ("radar.json", "heatmap.png", "notes.txt"):
        (out / name).write_text("from before")
    _run(tmp_path, replace(_components(), keypoints=None))
    assert {p.name for p in out.iterdir()} == {"annotated.mp4", "stats.json", "notes.txt"}
    assert (out / "notes.txt").read_text() == "from before"


@pytest.mark.usefixtures("fake_ffmpeg")
def test_annotated_video_has_no_speed_label_without_pitch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _spy_draw_frame(monkeypatch)
    _run(tmp_path, replace(_components(), keypoints=None))
    assert len(calls) == N_FRAMES
    assert all(c.speeds == {} for c in calls)


@pytest.mark.usefixtures("fake_ffmpeg")
def test_scene_cut_splits_tracks_without_pitch(tmp_path: Path) -> None:
    tracker = FakeTracker(_tracks_script(PEOPLE))
    components = replace(_components(ball=_cut_ball, tracker=tracker), keypoints=None)
    result = _run(tmp_path, components, clip=_cut_clip(tmp_path))
    assert tracker.resets == [CUT]
    assert _stats(result).tracks == []  # split at the cut, no track lasts 3 s


@pytest.mark.usefixtures("fake_ffmpeg")
def test_clip_without_any_homography_still_writes_all_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _spy_draw_frame(monkeypatch)
    unseen = FakeKeypointDetector(H_FULL, pitch_model(PitchConfig()), visible=lambda _: False)
    with structlog.testing.capture_logs() as logs:
        result = _run(tmp_path, _components(keypoints=unseen))

    assert {p.name for p in (tmp_path / "out").iterdir()} == set(ArtifactName)
    (line,) = (e for e in logs if e["event"] == "clip_analyzed")
    assert line["reliable_homography_share"] == 0.0

    radar = _radar(result)
    assert len(radar.frames) == N_FRAMES
    assert all(f.status is HomographyStatus.LOST for f in radar.frames)
    assert all(f.camera_polygon is None for f in radar.frames)
    assert all(f.players == [] for f in radar.frames)
    assert all(f.ball is None for f in radar.frames)
    stats = _stats(result)
    teams = {t.track_id: t.team for t in stats.tracks}
    # Teams still come from the crops; the goalkeeper falls back to image-space centroids.
    assert teams[1] == teams[2] == teams[5] != teams[3] == teams[4]
    assert all(t.max_speed_kmh is None and t.distance_m is None for t in stats.tracks)
    assert sum(stats.possession.values()) == pytest.approx(1.0)  # pixel-mode possession
    assert result.reliable_homography_share == 0.0
    # Speeds are hidden on the video too: no frame gets a speed label.
    assert len(calls) == N_FRAMES
    assert all(c.speeds == {} for c in calls)


@pytest.mark.usefixtures("fake_ffmpeg")
def test_ball_and_its_owner_reach_the_frame_they_belong_to(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    leaves, arrives, unseen = 8, 23, 3

    def true_xy(i: int) -> tuple[float, float]:
        """At player 1's feet, then a straight pass to player 3."""
        share = min(max((i - leaves) / (arrives - leaves), 0.0), 1.0)
        return 25.0 + i + 80.0 * share, 70.0

    def seen_xy(i: int) -> tuple[float, float] | None:
        return None if i == unseen else true_xy(i)

    calls = _spy_draw_frame(monkeypatch)
    result = _run(tmp_path, _components(ball=seen_xy))

    assert len(calls) == N_FRAMES
    np.testing.assert_allclose(
        [c.ball_xy for c in calls], [true_xy(i) for i in range(N_FRAMES)], atol=1e-6
    )
    assert [i for i, c in enumerate(calls) if c.interpolated] == [unseen]
    owners = [c.owner_id for c in calls]
    assert owners[: leaves + 1] == [1] * (leaves + 1)
    assert owners[leaves + 1 : arrives] == [None] * (arrives - leaves - 1)
    assert owners[arrives:] == [3] * (N_FRAMES - arrives)
    # The passing team keeps the possession share until the ball arrives.
    stats = _stats(result)
    team = {t.track_id: t.team for t in stats.tracks}[1]
    assert team is not None
    assert stats.possession[team] == pytest.approx(arrives / N_FRAMES)


@pytest.mark.usefixtures("fake_ffmpeg")
def test_brighter_box_elsewhere_does_not_take_the_ball(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def script(i: int) -> Detections:
        places, confidence = [_ball_xy(i)], [0.5]
        if i % 3 == 0:  # a shoe, each time at another player
            places.append((140.0, 10.0) if i % 2 else (60.0, 90.0))
            confidence.append(0.8)
        return Detections(
            xyxy=np.array([[x - 2, y - 2, x + 2, y + 2] for x, y in places]),
            confidence=np.array(confidence),
            roles=(Role.BALL,) * len(places),
        )

    calls = _spy_draw_frame(monkeypatch)
    components = _components(detector=FakeDetector(script))
    _run(tmp_path, replace(components, keypoints=None))
    np.testing.assert_allclose([c.ball_xy for c in calls], [_ball_xy(i) for i in range(N_FRAMES)])


@pytest.mark.usefixtures("fake_ffmpeg")
def test_clip_without_detections_completes(tmp_path: Path) -> None:
    clip = _write_clip(tmp_path / "empty.avi", people=(), ball=None)
    result = _run(tmp_path, _components(people=(), ball=None), clip=clip)

    radar = _radar(result)
    assert len(radar.frames) == N_FRAMES
    assert all(f.players == [] and f.ball is None for f in radar.frames)
    stats = _stats(result)
    assert stats.tracks == []
    assert stats.possession == {}
    assert result.radar is not None
    for path in (result.radar, result.stats):
        assert "NaN" not in path.read_text()
        json.loads(path.read_text())
    assert result.heatmap is not None
    assert result.heatmap.is_file()


@pytest.mark.usefixtures("fake_ffmpeg")
def test_reliable_share_counts_reliable_frames(tmp_path: Path) -> None:
    pitch = pitch_model(PitchConfig())
    keypoints = FakeKeypointDetector(H_FULL, pitch, visible=lambda i: i < 20)
    result = _run(tmp_path, _components(keypoints=keypoints))

    statuses = [f.status for f in _radar(result).frames]
    hold = 5  # 0.5 s at 10 fps
    assert statuses[:20] == [HomographyStatus.RELIABLE] * 20
    assert statuses[20 : 20 + hold] == [HomographyStatus.HELD] * hold
    assert statuses[20 + hold :] == [HomographyStatus.LOST] * (N_FRAMES - 20 - hold)
    assert result.reliable_homography_share == pytest.approx(20 / 30)
    # HELD frames still place players on the radar, but they never count as reliable.
    assert _radar(result).frames[22].players


def test_annotated_video_has_same_frame_count(tmp_path: Path) -> None:
    have = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
    if not have:
        if os.environ.get("FUTBOL_EYE_REQUIRE_FFMPEG") == "1":
            pytest.fail("FUTBOL_EYE_REQUIRE_FFMPEG=1 but ffmpeg/ffprobe is not on PATH")
        pytest.skip("ffmpeg/ffprobe not installed")
    result = _run(tmp_path, _components())
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
            "-show_entries", "stream=codec_name,nb_read_frames,width,height",
            "-of", "json", str(result.annotated),
        ],
        capture_output=True,
        text=True,
        check=True,
    )  # fmt: skip
    stream = json.loads(probe.stdout)["streams"][0]
    assert stream["codec_name"] == "h264"
    assert int(stream["nb_read_frames"]) == N_FRAMES
    assert (stream["width"], stream["height"]) == (WIDTH, HEIGHT)


CUT = 15


def _cut_ball(i: int) -> tuple[float, float] | None:
    # Seen until frame 13 and again from frame 17: the 3-frame gap straddles the cut and is
    # short enough (<= 1 s) to be interpolated if the cut were ignored.
    return None if CUT - 2 <= i <= CUT + 1 else _ball_xy(i)


def _cut_clip(tmp_path: Path) -> Path:
    return _write_clip(
        tmp_path / "cut.avi", ball=_cut_ball, background=lambda i: GRASS if i < CUT else STAND
    )


@pytest.mark.usefixtures("fake_ffmpeg")
def test_scene_cut_splits_tracks_and_ball(tmp_path: Path) -> None:
    tracker = FakeTracker(_tracks_script(PEOPLE))  # ids restart after the cut: same raw ids
    result = _run(tmp_path, _components(ball=_cut_ball, tracker=tracker), clip=_cut_clip(tmp_path))

    assert tracker.resets == [CUT]
    radar = _radar(result)
    assert all(f.status is HomographyStatus.RELIABLE for f in radar.frames)
    before = {p.id for p in radar.frames[CUT - 1].players}
    after = {p.id for p in radar.frames[CUT].players}
    assert before == {1, 2, 3, 4, 5, 6}
    assert len(after) == 6
    assert before.isdisjoint(after)
    for f in radar.frames[CUT - 2 : CUT + 2]:
        assert f.ball is None  # the gap straddles the cut: never interpolated across it
    assert radar.frames[CUT + 2].ball is not None
    # Raw id 1 before and after the cut are two tracks; neither lasts 3 s, so no row.
    assert _stats(result).tracks == []


@pytest.mark.usefixtures("fake_ffmpeg")
def test_scene_cut_resets_homography_hold(tmp_path: Path) -> None:
    pitch = pitch_model(PitchConfig())
    # No keypoints after the cut: without a reset the old homography would be HELD there.
    keypoints = FakeKeypointDetector(H_FULL, pitch, visible=lambda i: i < CUT)
    result = _run(
        tmp_path,
        _components(ball=_cut_ball, keypoints=keypoints),
        clip=_cut_clip(tmp_path),
    )

    radar = _radar(result)
    assert radar.frames[CUT - 1].status is HomographyStatus.RELIABLE
    assert all(f.status is HomographyStatus.LOST for f in radar.frames[CUT:])


@pytest.mark.usefixtures("fake_ffmpeg")
def test_ball_gap_inside_one_shot_is_interpolated(tmp_path: Path) -> None:
    clip = _write_clip(tmp_path / "gap.avi", ball=_cut_ball)
    result = _run(tmp_path, _components(ball=_cut_ball), clip=clip)

    frames = _radar(result).frames
    for f in frames[CUT - 2 : CUT + 2]:
        assert f.ball is not None
        assert f.ball.interpolated
    assert frames[0].ball is not None
    assert not frames[0].ball.interpolated


@pytest.mark.usefixtures("fake_ffmpeg")
def test_player_above_horizon_gets_no_pitch_position(tmp_path: Path) -> None:
    people = (
        Person(1, Role.PLAYER, RED, 70, -10, vx=0.0),  # feet on row 10, above the horizon
        Person(2, Role.PLAYER, BLUE, 70, 50, vx=0.0),  # feet on row 70
    )
    clip = _write_clip(tmp_path / "horizon.avi", people=people, ball=None)
    pitch = pitch_model(PitchConfig())
    result = _run(
        tmp_path,
        _components(people=people, ball=None, keypoints=FakeKeypointDetector(H_HORIZON, pitch)),
        clip=clip,
    )

    for frame in _radar(result).frames:
        assert frame.status is HomographyStatus.RELIABLE
        assert [p.id for p in frame.players] == [2]
        (player,) = frame.players
        assert player.x == pytest.approx(49.54, abs=0.05)
        assert player.y == pytest.approx(67.63, abs=0.05)


@pytest.mark.usefixtures("fake_ffmpeg")
def test_analyze_clip_creates_out_dir(tmp_path: Path) -> None:
    video = _write_clip(tmp_path / "clip.avi")
    out = tmp_path / "missing" / "out"
    result = analyze_clip(video, out, _components(), PipelineConfig())
    assert out.is_dir()
    assert result.stats.parent == out
    assert result.stats.is_file()


def test_pitch_model_comes_from_pitch_config() -> None:
    pitch = pitch_model(PitchConfig(length_m=100.0, width_m=64.0))
    assert (pitch.length_m, pitch.width_m) == (100.0, 64.0)


def test_components_pitch_must_match_config(tmp_path: Path) -> None:
    components = replace(_components(), pitch=pitch_model(PitchConfig(length_m=100.0)))
    with pytest.raises(ValueError, match="pitch"):
        _run(tmp_path, components)


@pytest.mark.usefixtures("fake_ffmpeg")
def test_team_clusterer_uses_configured_degenerate_tolerance(tmp_path: Path) -> None:
    # A huge tolerance makes the distinct kit colours count as identical: everyone is team 0.
    base = PipelineConfig()
    cfg = base.model_copy(
        update={"teams": base.teams.model_copy(update={"degenerate_embedding_rtol": 1e9})}
    )
    result = _run(tmp_path, _components(), cfg=cfg)
    stats = _stats(result)
    assert {t.track_id for t in stats.tracks} == {1, 2, 3, 4, 5}
    assert all(t.team == 0 for t in stats.tracks)
