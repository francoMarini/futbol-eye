"""Unit tests of the pipeline stage helpers on hand-built pass-1 records."""

from __future__ import annotations

import numpy as np
import pytest

from futbol_eye.ball.recovery import BallTrack
from futbol_eye.domain.types import FloatArray, HomographyStatus, Role, Tracks
from futbol_eye.pipeline.analysis import build_series, track_roles
from futbol_eye.pipeline.outputs import ball_trail
from futbol_eye.pipeline.scan import FrameRecord, Scan, _ShotIds, project_on_ground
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


def _record(
    status: HomographyStatus,
    boxes: list[list[float]],
    ids: list[int],
    *,
    cut: bool = False,
    roles: tuple[Role, ...] | None = None,
) -> FrameRecord:
    tracks = Tracks(
        xyxy=np.array(boxes, dtype=np.float64).reshape(-1, 4),
        confidence=np.ones(len(ids)),
        roles=roles or tuple(Role.PLAYER for _ in ids),
        track_ids=np.array(ids, dtype=np.int64),
    )
    foot = np.array([[1.0 * k, 2.0] for k in range(len(ids))]).reshape(-1, 2)
    return FrameRecord(
        tracks=tracks,
        foot_pitch=foot,
        ball_image=np.full(2, np.nan),
        ball_pitch=np.full(2, np.nan),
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


def test_track_role_is_the_majority_role() -> None:
    box = [[40.0, 40.0, 50.0, 60.0]]
    scan = Scan(
        records=(
            _record(HomographyStatus.LOST, box, [3], roles=(Role.GOALKEEPER,)),
            _record(HomographyStatus.LOST, box, [3], roles=(Role.PLAYER,)),
            _record(HomographyStatus.LOST, box, [3], roles=(Role.GOALKEEPER,)),
        ),
        frame_size=SIZE,
    )
    assert track_roles(scan) == {3: Role.GOALKEEPER}


def test_shot_ids_keep_first_shot_and_never_reuse_ids() -> None:
    ids = _ShotIds()
    np.testing.assert_array_equal(ids(np.array([1, 4])), [1, 4])
    ids.new_shot()
    np.testing.assert_array_equal(ids(np.array([1, 2])), [5, 6])
    np.testing.assert_array_equal(ids(np.array([2, 3])), [6, 7])
    ids.new_shot()
    np.testing.assert_array_equal(ids(np.array([1])), [8])
    assert ids(np.zeros(0, dtype=np.int64)).shape == (0,)


def test_ball_trail_never_spans_a_cut() -> None:
    n = 10
    ball = BallTrack(
        image_xy=np.arange(2 * n, dtype=np.float64).reshape(n, 2),
        pitch_xy=np.full((n, 2), np.nan),
        interpolated=np.arange(n) % 2 == 0,
    )
    breaks = np.zeros(n, dtype=np.bool_)
    breaks[6] = True
    pts, flags = ball_trail(ball, breaks, 8, length=5)
    np.testing.assert_array_equal(pts, ball.image_xy[6:9])  # starts at the cut frame
    np.testing.assert_array_equal(flags, ball.interpolated[6:9])
    pts, _ = ball_trail(ball, breaks, 5, length=5)
    np.testing.assert_array_equal(pts, ball.image_xy[1:6])  # the cut is ahead: full length
    pts, _ = ball_trail(ball, breaks, 6, length=1)
    np.testing.assert_array_equal(pts, ball.image_xy[6:7])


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
