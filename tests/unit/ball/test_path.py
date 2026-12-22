"""The ball path: which candidate, if any, is the ball in each frame."""

import json
import time
from pathlib import Path

import numpy as np
import pytest

from futbol_eye.ball.path import BallCandidates, ball_candidates, choose_ball_path
from futbol_eye.config import BallConfig
from futbol_eye.domain.types import Detections, FloatArray, Role

CFG = BallConfig()
FPS = 25.0
DIAG = 1000.0
# At 25 fps a link may cover 30 px per frame on this diagonal, and 4 px per frame are free.
Candidate = tuple[float, float, float]  # x, y, confidence
FIXTURE = Path(__file__).parents[2] / "fixtures" / "ball_candidates.json"


def _frame(*candidates: Candidate) -> BallCandidates:
    rows = np.array(candidates, dtype=np.float64).reshape(-1, 3)
    return BallCandidates(xy=rows[:, :2], confidence=rows[:, 2])


def _path(
    frames: list[BallCandidates],
    *,
    fps: float = FPS,
    cuts: tuple[int, ...] = (),
    cfg: BallConfig = CFG,
) -> FloatArray:
    breaks = np.zeros(len(frames), dtype=np.bool_)
    breaks[list(cuts)] = True
    return choose_ball_path(frames, fps, DIAG, cfg, breaks).image_xy


def _seen(path: FloatArray) -> list[int]:
    return np.flatnonzero(np.isfinite(path).all(axis=1)).tolist()


def test_candidates_are_the_centres_of_all_ball_boxes() -> None:
    dets = Detections(
        xyxy=np.array([[0, 0, 10, 10], [100, 100, 120, 140], [5, 5, 9, 9]], dtype=np.float64),
        confidence=np.array([0.4, 0.9, 0.99]),
        roles=(Role.BALL, Role.BALL, Role.PLAYER),
    )
    out = ball_candidates(dets)
    np.testing.assert_allclose(out.xy, [[5.0, 5.0], [110.0, 120.0]])
    np.testing.assert_allclose(out.confidence, [0.4, 0.9])


def test_no_ball_box_gives_no_candidate() -> None:
    out = ball_candidates(Detections.empty())
    assert out.xy.shape == (0, 2)
    assert out.confidence.shape == (0,)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
@pytest.mark.parametrize("field", ["confidence", "xyxy"])
def test_candidates_that_are_not_finite_are_dropped(field: str, bad: float) -> None:
    xyxy = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float64)
    confidence = np.array([0.8, 0.5])
    if field == "xyxy":
        xyxy[0, 3] = bad
    else:
        confidence[0] = bad
    out = ball_candidates(
        Detections(xyxy=xyxy, confidence=confidence, roles=(Role.BALL, Role.BALL))
    )
    np.testing.assert_allclose(out.xy, [[25.0, 25.0]])
    np.testing.assert_allclose(out.confidence, [0.5])


def test_candidates_reject_inconsistent_shapes() -> None:
    with pytest.raises(ValueError, match="confidence"):
        BallCandidates(xy=np.zeros((2, 2)), confidence=np.zeros(3))
    with pytest.raises(ValueError, match="xy"):
        BallCandidates(xy=np.zeros((2, 3)), confidence=np.zeros(2))


def test_smooth_path_beats_more_confident_boxes_elsewhere() -> None:
    # The ball rolls at 3 px per frame; a brighter shoe shows up somewhere else every other frame.
    frames = [
        _frame((100.0 + 3 * i, 200.0, 0.5), *([(600.0 + 37 * i, 500.0, 0.8)] if i % 2 else []))
        for i in range(20)
    ]
    np.testing.assert_allclose(_path(frames), [[100.0 + 3 * i, 200.0] for i in range(20)])


def test_lone_far_box_is_skipped_and_the_path_goes_on() -> None:
    frames = [_frame((100.0 + i, 200.0, 0.6)) for i in range(11)]
    frames[5] = _frame((700.0, 200.0, 0.9))
    path = _path(frames)
    assert _seen(path) == [i for i in range(11) if i != 5]


@pytest.mark.parametrize(("step", "linked"), [(29.0, True), (31.0, False)])
def test_link_speed_limit(step: float, linked: bool) -> None:
    # Too little evidence on each side to pay for a restart, so only a link keeps both.
    path = _path([_frame((100.0, 100.0, 0.6)), _frame((100.0 + step, 100.0, 0.6))])
    assert len(_seen(path)) == (2 if linked else 1)


@pytest.mark.parametrize("fps", [24.0, 25.0, 29.97, 30.0, 50.0, 60.0])
@pytest.mark.parametrize("elapsed", [1, 2, 3])
def test_link_at_exactly_the_speed_limit_is_allowed(fps: float, elapsed: int) -> None:
    limit = CFG.max_link_speed_diag_per_s * DIAG * elapsed / fps
    for start in np.arange(0.0, 600.0, 7.3):

        def seen(step: float, x: float = start) -> int:
            ends = _frame((x, 100.0, 0.6)), _frame((x + step, 100.0, 0.6))
            return len(_seen(_path([ends[0], *[_frame()] * (elapsed - 1), ends[1]], fps=fps)))

        assert seen(limit) == 2
        assert seen(limit * 1.0001) == 1


@pytest.mark.parametrize(("elapsed", "linked"), [(25, True), (26, False)])
def test_link_time_limit(elapsed: int, linked: bool) -> None:
    frames = [_frame() for _ in range(elapsed + 1)]
    frames[0] = frames[-1] = _frame((100.0, 100.0, 0.6))
    assert len(_seen(_path(frames))) == (2 if linked else 1)


@pytest.mark.parametrize(("fps", "stays", "moves"), [(25.0, 7, 8), (50.0, 14, 16)])
def test_path_restarts_elsewhere_only_when_the_evidence_pays_for_it(
    fps: float, stays: int, moves: int
) -> None:
    # At confidence 0.6 a restart (0.12 s) is paid back by 0.3 s of ball: 7.5 frames at 25 fps.
    def seen(n_after: int) -> list[int]:
        frames = [_frame((100.0, 100.0, 0.6)) for _ in range(40)]
        frames += [_frame((800.0, 500.0, 0.6)) for _ in range(n_after)]
        return _seen(_path(frames, fps=fps))

    assert seen(stays) == list(range(40))
    assert seen(moves) == list(range(40 + moves))


@pytest.mark.parametrize("fps", [25.0, 50.0])
@pytest.mark.parametrize(("skipped", "linked"), [(4, True), (5, True), (6, False)])
def test_each_skipped_frame_costs(fps: float, skipped: int, linked: bool) -> None:
    # The second box is worth 0.055 frames of score, and every frame skipped costs 0.01.
    frames = [_frame((100.0, 100.0, 0.6)), *[_frame()] * skipped, _frame((100.0, 100.0, 0.255))]
    assert len(_seen(_path(frames, fps=fps))) == (2 if linked else 1)


@pytest.mark.parametrize("fps", [25.0, 50.0])
def test_speed_is_paid_once_per_link(fps: float) -> None:
    # 0.15 diagonals per second over 4 frames: 0.012 for the speed and 0.03 for the 3 frames
    # skipped, less than the 0.05 the second box is worth. Paid per frame, the speed would be 0.048.
    far = _frame((100.0 + 600.0 / fps, 100.0, 0.25))
    frames = [_frame((100.0, 100.0, 0.6)), *[_frame()] * 3, far]
    assert len(_seen(_path(frames, fps=fps))) == 2


def test_shortest_of_equal_links_wins() -> None:
    # Without costs both earlier boxes link to the last one with the same score. They are too far
    # apart to link to each other.
    cfg = BallConfig(speed_cost=0.0, skipped_frame_cost=0.0)
    frames = [_frame((60.0, 100.0, 0.5)), _frame((120.0, 100.0, 0.5)), _frame((100.0, 100.0, 0.5))]
    assert _seen(_path(frames, cfg=cfg)) == [1, 2]


def test_restart_is_reported_where_the_new_chain_starts() -> None:
    here, there = _frame((100.0, 100.0, 0.6)), _frame((800.0, 500.0, 0.6))
    frames = [_frame(), *[here] * 10, *[_frame()] * 3, *[there] * 10, *[here] * 10]
    breaks = np.zeros(len(frames), dtype=np.bool_)
    breaks[24] = True  # the last jump is a scene cut, not a restart
    path = choose_ball_path(frames, FPS, DIAG, CFG, breaks)
    assert np.flatnonzero(path.restarts).tolist() == [14]


def test_smooth_path_with_a_gap_has_no_restart() -> None:
    frames = [_frame((100.0 + 3 * i, 200.0, 0.6)) if i % 5 else _frame() for i in range(30)]
    assert not choose_ball_path(frames, FPS, DIAG, CFG).restarts.any()


def test_first_chain_is_free() -> None:
    np.testing.assert_allclose(_path([_frame((10.0, 20.0, 0.3))]), [[10.0, 20.0]])


def test_box_below_the_neutral_confidence_is_no_ball_on_its_own() -> None:
    assert _seen(_path([_frame((10.0, 20.0, 0.15))])) == []


def test_no_link_crosses_a_cut() -> None:
    frames = [_frame((100.0, 100.0, 0.6)) for _ in range(5)]
    frames += [_frame((800.0, 500.0, 0.6)) for _ in range(4)]
    assert _seen(_path(frames)) == list(range(5))
    assert _seen(_path(frames, cuts=(5,))) == list(range(9))


def test_shots_are_solved_on_their_own() -> None:
    # The first frame after the cut is ambiguous: the place of the ball before the cut must not
    # count, only what comes after.
    before = [_frame((100.0, 100.0, 0.9)) for _ in range(10)]
    after = [_frame((100.0, 100.0, 0.5), (800.0, 500.0, 0.5))]
    after += [_frame((800.0, 500.0, 0.5)) for _ in range(5)]
    path = _path(before + after, cuts=(10,))
    np.testing.assert_allclose(path[10:], [[800.0, 500.0]] * 6)


def test_same_motion_gives_the_same_path_at_twice_the_frame_rate() -> None:
    def frames(fps: float) -> list[BallCandidates]:
        out = []
        for i in range(int(2 * fps)):
            t = i / fps
            ball = (100.0 + 90.0 * t, 200.0, 0.5)
            shoe = (700.0, 500.0 + 60.0 * t, 0.7)
            out.append(_frame(ball, shoe) if 0.8 <= t < 1.2 else _frame(ball))
        return out

    slow, fast = _path(frames(25.0)), _path(frames(50.0), fps=50.0)
    np.testing.assert_allclose(fast[::2], slow)
    assert (slow[:, 1] == 200.0).all()


def test_ties_resolve_the_same_way_every_time() -> None:
    frames = [_frame((100.0, 100.0, 0.5), (900.0, 100.0, 0.5)) for _ in range(6)]
    first = _path(frames)
    assert len({tuple(p) for p in first}) == 1  # one of the two, not a mix
    np.testing.assert_array_equal(_path(frames), first)


@pytest.mark.parametrize("n", [0, 8])
def test_clip_without_candidates_has_no_ball(n: int) -> None:
    path = _path([_frame() for _ in range(n)])
    assert path.shape == (n, 2)
    assert np.isnan(path).all()


def test_breaks_are_optional_and_must_match_the_clip() -> None:
    frames = [_frame((10.0, 20.0, 0.5))]
    np.testing.assert_allclose(choose_ball_path(frames, FPS, DIAG, CFG).image_xy, [[10.0, 20.0]])
    with pytest.raises(ValueError, match="breaks"):
        choose_ball_path(frames, FPS, DIAG, CFG, np.zeros(2, dtype=np.bool_))


@pytest.mark.parametrize("fps", [0.0, -25.0, float("nan"), float("inf")])
def test_invalid_fps_raises(fps: float) -> None:
    with pytest.raises(ValueError, match="fps"):
        choose_ball_path([_frame()], fps, DIAG, CFG)


@pytest.mark.parametrize("diag", [0.0, -1.0, float("nan")])
def test_invalid_frame_diagonal_raises(diag: float) -> None:
    with pytest.raises(ValueError, match="frame_diag"):
        choose_ball_path([_frame()], FPS, diag, CFG)


def test_real_candidates_stay_on_the_ball_instead_of_bright_shoes() -> None:
    """45 frames of a real clip in which the most confident box is a shoe in every third frame."""
    data = json.loads(FIXTURE.read_text())
    first = data["first_frame"]
    frames = [
        BallCandidates(
            xy=np.array(f["xy"], dtype=np.float64).reshape(-1, 2),
            confidence=np.array(f["confidence"], dtype=np.float64),
        )
        for f in data["frames"]
    ]
    diag = float(np.hypot(*data["frame_size"]))
    path = choose_ball_path(frames, data["fps"], diag, CFG).image_xy

    # Frames 106 to 139: the ball rolls slowly from x = 727 to 675 and back to 682.
    # Frames 100 to 105 are left out because the path is not on the ball yet: it sits on another
    # candidate until frame 102, then moves 133 px to the ball, which it reaches in frame 106.
    # Frames 140 to 144 are left out because the last ones have no later frames to settle them.
    window = slice(106 - first, 140 - first)
    ball = path[window]
    seen = np.isfinite(ball).all(axis=1)
    assert np.flatnonzero(~seen).tolist() == [131 - 106, 136 - 106]
    assert ((ball[seen] > (670.0, 455.0)) & (ball[seen] < (730.0, 472.0))).all()
    steps = np.linalg.norm(np.diff(ball[seen], axis=0), axis=1)
    assert steps.max() < 10.0

    top = np.array([f.xy[f.confidence.argmax()] for f in frames[window]])
    assert (np.linalg.norm(np.diff(top, axis=0), axis=1) > 100.0).sum() >= 10


def test_900_frames_with_10_candidates_are_fast() -> None:
    rng = np.random.default_rng(0)
    frames = [
        BallCandidates(xy=rng.uniform(0, 1000, (10, 2)), confidence=rng.uniform(0.1, 0.9, 10))
        for _ in range(900)
    ]
    start = time.perf_counter()
    _path(frames, fps=30.0)
    assert time.perf_counter() - start < 1.0
