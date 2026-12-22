"""Unit tests of the pipeline stage helpers on hand-built pass-1 records."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from futbol_eye.ball.path import BallCandidates
from futbol_eye.config import PipelineConfig
from futbol_eye.domain.types import FloatArray, HomographyStatus, KitColor, Role, Tracks
from futbol_eye.pipeline.analysis import build_series, kit_votes, recover_ball, role_votes
from futbol_eye.pipeline.scan import FrameRecord, Scan, _ShotIds, project_on_ground
from futbol_eye.pipeline.split import split_switched_tracks
from futbol_eye.pitch.tracker import FrameHomography

SIZE = (160, 96)
MARGIN = 0.05
H_FULL: FloatArray = np.diag([105.0 / 160, 68.0 / 96, 1.0])
# Horizon on row 16, as in test_pipeline.
H_HORIZON: FloatArray = np.array(
    [
        [0.5, 52.5 / 64, -52.5 * 16 / 64 - 40.0],
        [0.0, 70.0 / 64, -70.0 * 16 / 64 - 2.0],
        [0.0, 1.0 / 64, -16.0 / 64],
    ]
)


def _fh(status: HomographyStatus, matrix: FloatArray | None = H_FULL) -> FrameHomography:
    return FrameHomography(status, matrix, None, None)


def _record(  # noqa: PLR0913 - test helper, every knob is a keyword
    status: HomographyStatus,
    boxes: list[list[float]],
    ids: list[int],
    *,
    cut: bool = False,
    roles: tuple[Role, ...] | None = None,
    ball: list[tuple[float, float, float]] | None = None,
    kits: tuple[KitColor | None, ...] | None = None,
) -> FrameRecord:
    tracks = Tracks(
        xyxy=np.array(boxes, dtype=np.float64).reshape(-1, 4),
        confidence=np.ones(len(ids)),
        roles=roles or tuple(Role.PLAYER for _ in ids),
        track_ids=np.array(ids, dtype=np.int64),
    )
    candidates = np.array(ball or [], dtype=np.float64).reshape(-1, 3)
    foot = np.array([[1.0 * k, 2.0] for k in range(len(ids))]).reshape(-1, 2)
    return FrameRecord(
        tracks=tracks,
        kit_colors=kits or (None,) * len(ids),
        foot_pitch=foot,
        ball_candidates=BallCandidates(xy=candidates[:, :2], confidence=candidates[:, 2]),
        homography=_fh(status),
        scene_cut=cut,
    )


def test_series_reliable_only_on_reliable_frames_and_carry_cuts() -> None:
    box = [[40.0, 40.0, 50.0, 60.0]]
    scan = Scan(
        records=(
            _record(HomographyStatus.RELIABLE, box, [7]),
            _record(HomographyStatus.HELD, box, [7]),
            _record(HomographyStatus.LOST, box, [7]),
            _record(HomographyStatus.RELIABLE, box, [7], cut=True),
            _record(HomographyStatus.RELIABLE, [[0.0, 40.0, 10.0, 96.0]], [7]),
        ),
        frame_size=SIZE,
    )
    (series,) = build_series(scan).values()
    np.testing.assert_array_equal(series.frames, [0, 1, 2, 3, 4])
    np.testing.assert_array_equal(series.reliable, [True, False, False, True, True])
    assert series.scene_cut is not None
    np.testing.assert_array_equal(series.scene_cut, [False, False, False, True, False])
    np.testing.assert_array_equal(series.touches_edge, [False, False, False, False, True])
    np.testing.assert_array_equal(scan.breaks, [False, False, False, True, False])


def test_role_votes_count_the_frames_of_each_track() -> None:
    box = [40.0, 40.0, 50.0, 60.0]
    scan = Scan(
        records=(
            _record(HomographyStatus.LOST, [box], [3], roles=(Role.GOALKEEPER,)),
            _record(HomographyStatus.LOST, [box] * 2, [3, 4], roles=(Role.PLAYER, Role.REFEREE)),
            _record(HomographyStatus.LOST, [box], [3], roles=(Role.GOALKEEPER,)),
        ),
        frame_size=SIZE,
    )
    assert role_votes(scan) == {
        3: {Role.GOALKEEPER: 2, Role.PLAYER: 1},
        4: {Role.REFEREE: 1},
    }


BOX = [40.0, 40.0, 50.0, 60.0]
BLUE, YELLOW, BLACK, GREEN = KitColor.BLUE, KitColor.YELLOW, KitColor.BLACK, KitColor.GREEN
P, R = Role.PLAYER, Role.REFEREE


def _kit_scan(tracks: dict[int, tuple[Role, list[KitColor | None]]]) -> Scan:
    """One frame per colour; every track of `{id: (role, colour per frame)}` starts in frame 0."""
    n = max((len(colors) for _, colors in tracks.values()), default=0)
    records = []
    for i in range(n):
        seen = {tid: (r, c[i]) for tid, (r, c) in tracks.items() if i < len(c)}
        records.append(
            _record(
                HomographyStatus.LOST,
                [BOX] * len(seen),
                list(seen),
                roles=tuple(r for r, _ in seen.values()),
                kits=tuple(c for _, c in seen.values()),
            )
        )
    return Scan(records=tuple(records), frame_size=SIZE)


def _ids(scan: Scan) -> list[list[int]]:
    return [r.tracks.track_ids.tolist() for r in scan.records]


def test_kit_votes_count_the_colours_of_each_track() -> None:
    scan = _kit_scan({3: (P, [BLUE, None, BLUE, GREEN]), 4: (R, [None])})
    assert kit_votes(scan) == {3: {BLUE: 2, GREEN: 1}, 4: {}}


def test_split_tracks_get_new_unique_ids_in_order_of_appearance() -> None:
    scan = _kit_scan(
        {
            9: (P, [BLUE] * 60 + [YELLOW] * 40),
            2: (P, [YELLOW] * 30 + [None] * 2 + [BLUE] * 68),
            5: (P, [BLUE] * 60 + [YELLOW] * 40),
            7: (P, [BLUE] * 100),
        }
    )
    split = split_switched_tracks(scan, 25.0, PipelineConfig())
    assert _ids(split) == ([[9, 2, 5, 7]] * 32 + [[9, 10, 5, 7]] * 28 + [[12, 10, 11, 7]] * 40)
    # Only the ids change, and the same input always gives the same ones.
    for old, new in zip(scan.records, split.records, strict=True):
        assert new.kit_colors == old.kit_colors
        assert new.tracks.roles == old.tracks.roles
        np.testing.assert_array_equal(new.tracks.xyxy, old.tracks.xyxy)
    assert _ids(split_switched_tracks(scan, 25.0, PipelineConfig())) == _ids(split)
    assert _ids(scan) == [[9, 2, 5, 7]] * 100


def test_track_with_two_switches_becomes_three_tracks() -> None:
    scan = _kit_scan(
        {
            1: (P, [BLUE] * 80 + [YELLOW] * 60 + [BLUE] * 20),
            2: (P, [YELLOW] * 160),
        }
    )
    split = split_switched_tracks(scan, 25.0, PipelineConfig())
    assert _ids(split) == [[1, 2]] * 80 + [[3, 2]] * 60 + [[4, 2]] * 20


def test_referee_shirt_counts_only_when_read_as_referee() -> None:
    teams = {2: (P, [BLUE] * 200), 3: (P, [YELLOW] * 200)}
    switch: list[KitColor | None] = [BLACK] * 40 + [YELLOW] * 60
    cfg = PipelineConfig()
    without = _kit_scan({1: (P, switch), **teams})
    assert _ids(split_switched_tracks(without, 25.0, cfg)) == _ids(without)
    seen = _kit_scan({1: (P, switch), **teams, 4: (R, [BLACK] * 30)})
    assert [ids[0] for ids in _ids(split_switched_tracks(seen, 25.0, cfg))[:100]] == (
        [1] * 40 + [5] * 60
    )


@pytest.mark.parametrize(
    "tracks",
    [
        {},
        {1: (P, [None] * 50)},  # empty crops
        {1: (P, [BLUE] * 100), 2: (P, [BLUE] * 100)},  # both teams in the same colour
        {1: (P, [BLUE] * 50 + [GREEN] * 50), 2: (P, [BLUE] * 100), 3: (P, [YELLOW] * 100)},
    ],
)
def test_nothing_to_split(tracks: dict[int, tuple[Role, list[KitColor | None]]]) -> None:
    scan = _kit_scan(tracks)
    assert _ids(split_switched_tracks(scan, 25.0, PipelineConfig())) == _ids(scan)


def test_shot_ids_keep_first_shot_and_never_reuse_ids() -> None:
    ids = _ShotIds()
    np.testing.assert_array_equal(ids(np.array([1, 4])), [1, 4])
    ids.new_shot()
    np.testing.assert_array_equal(ids(np.array([1, 2])), [5, 6])
    np.testing.assert_array_equal(ids(np.array([2, 3])), [6, 7])
    ids.new_shot()
    np.testing.assert_array_equal(ids(np.array([1])), [8])
    assert ids(np.zeros(0, dtype=np.int64)).shape == (0,)


def test_ground_projection_drops_points_above_the_horizon() -> None:
    fh = _fh(HomographyStatus.RELIABLE, H_HORIZON)
    pts = np.array([[75.0, 10.0], [75.0, 17.0], [75.0, 70.0], [np.nan, 70.0]])
    out = project_on_ground(fh, pts, SIZE, MARGIN)
    assert np.isnan(out[0]).all()  # behind the camera: would be mirrored to y > 68 m
    assert np.isnan(out[1]).all()  # in front, but beyond the horizon margin
    np.testing.assert_allclose(out[2], [49.537, 67.630], atol=1e-3)
    assert np.isnan(out[3]).all()


def test_ground_projection_is_sign_invariant() -> None:
    pts = np.array([[75.0, 10.0], [75.0, 70.0]])
    pos = project_on_ground(_fh(HomographyStatus.RELIABLE, H_HORIZON), pts, SIZE, MARGIN)
    neg = project_on_ground(_fh(HomographyStatus.RELIABLE, -H_HORIZON), pts, SIZE, MARGIN)
    np.testing.assert_array_equal(np.isnan(pos), np.isnan(neg))
    np.testing.assert_allclose(pos[1], neg[1])


@pytest.mark.parametrize("matrix", [None, np.zeros((3, 3))])
def test_ground_projection_without_usable_matrix_is_nan(matrix: FloatArray | None) -> None:
    status = HomographyStatus.LOST if matrix is None else HomographyStatus.RELIABLE
    out = project_on_ground(_fh(status, matrix), np.array([[1.0, 2.0]]), SIZE, MARGIN)
    assert out.shape == (1, 2)
    assert np.isnan(out).all()
    empty = project_on_ground(_fh(HomographyStatus.RELIABLE), np.zeros((0, 2)), SIZE, MARGIN)
    assert empty.shape == (0, 2)


def test_gap_is_filled_inside_a_chain_but_not_across_a_restart() -> None:
    # Three frames without a ball inside the first chain, then three where the path restarts.
    here, there = [(10.0, 20.0, 0.6)], [(150.0, 90.0, 0.6)]
    seen = [here] * 10 + [[]] * 3 + [here] * 10 + [[]] * 3 + [there] * 10
    records = tuple(_record(HomographyStatus.RELIABLE, [], [], ball=b) for b in seen)
    scan = Scan(records=records, frame_size=SIZE)
    track = recover_ball(scan, 25.0, PipelineConfig())
    assert np.flatnonzero(track.interpolated).tolist() == [10, 11, 12]
    missing = np.isnan(track.image_xy).all(axis=1)
    assert np.flatnonzero(missing).tolist() == [23, 24, 25]
    assert np.isnan(track.pitch_xy[23:26]).all()
    np.testing.assert_allclose(track.image_xy[26:], [there[0][:2]] * 10)
    assert not scan.breaks.any()


@pytest.mark.parametrize("status", [HomographyStatus.RELIABLE, HomographyStatus.LOST])
def test_ball_is_the_path_and_its_pitch_position_is_the_chosen_candidate(
    status: HomographyStatus,
) -> None:
    ball, shoe = (40.0, 48.0, 0.5), (150.0, 90.0, 0.9)
    seen = [[ball], [ball, shoe], [], [ball], [ball]]
    records = tuple(_record(status, [], [], ball=b) for b in seen)
    if status is HomographyStatus.LOST:
        records = tuple(replace(r, homography=_fh(status, None)) for r in records)
    track = recover_ball(Scan(records=records, frame_size=SIZE), 25.0, PipelineConfig())
    np.testing.assert_allclose(track.image_xy, [ball[:2]] * 5)
    np.testing.assert_array_equal(track.interpolated, [False, False, True, False, False])
    if status is HomographyStatus.LOST:
        assert np.isnan(track.pitch_xy).all()
    else:
        np.testing.assert_allclose(track.pitch_xy, [[40 * 105 / 160, 48 * 68 / 96]] * 5)
