import numpy as np
import pytest

from futbol_eye.config import TrackingConfig
from futbol_eye.domain.types import Detections, Role

pytestmark = pytest.mark.integration

pytest.importorskip("trackers")
from futbol_eye.tracking.bytetrack import ByteTrackAdapter  # noqa: E402

FPS = 25.0
FRAMES = 50
BOX_W = 40.0
BOX_H = 100.0
CONF = 0.9


def _box(x: float, y: float) -> list[float]:
    return [x, y, x + BOX_W, y + BOX_H]


def _dets(boxes: list[list[float]], roles: list[Role]) -> Detections:
    return Detections(
        xyxy=np.array(boxes, dtype=np.float64).reshape(-1, 4),
        confidence=np.full(len(boxes), CONF),
        roles=tuple(roles),
    )


def test_ids_stable_through_crossing() -> None:
    adapter = ByteTrackAdapter(TrackingConfig(), fps=FPS)
    # Two people walk towards each other on slightly different rows and pass at mid-clip.
    first_ids: dict[str, int] = {}
    for i in range(FRAMES):
        left = _box(100.0 + 8.0 * i, 200.0)
        right = _box(500.0 - 8.0 * i, 230.0)
        tracks = adapter.update(_dets([left, right], [Role.PLAYER, Role.PLAYER]))
        if len(tracks) == 0:
            continue
        for box, name in ((left, "left"), (right, "right")):
            # Nearest tracked box by top-left corner; the rows differ, so it is unambiguous.
            distance = np.abs(tracks.xyxy[:, :2] - np.array(box[:2])).sum(axis=1)
            tid = int(tracks.track_ids[int(np.argmin(distance))])
            assert first_ids.setdefault(name, tid) == tid
    assert len(set(first_ids.values())) == 2


def test_ball_never_tracked() -> None:
    adapter = ByteTrackAdapter(TrackingConfig(), fps=FPS)
    for i in range(FRAMES):
        tracks = adapter.update(
            _dets(
                [_box(100.0 + i, 200.0), [300.0 + i, 300.0, 310.0 + i, 310.0]],
                [Role.GOALKEEPER, Role.BALL],
            )
        )
        assert Role.BALL not in tracks.roles
    assert tracks.roles == (Role.GOALKEEPER,)


def test_roles_follow_their_tracks() -> None:
    adapter = ByteTrackAdapter(TrackingConfig(), fps=FPS)
    for i in range(10):
        tracks = adapter.update(
            _dets(
                [_box(100.0 + i, 200.0), _box(500.0 - i, 200.0)],
                [Role.REFEREE, Role.PLAYER],
            )
        )
    by_x = sorted(zip(tracks.xyxy[:, 0], tracks.roles, strict=True))
    assert [role for _, role in by_x] == [Role.REFEREE, Role.PLAYER]


def test_empty_detections_give_empty_tracks() -> None:
    adapter = ByteTrackAdapter(TrackingConfig(), fps=FPS)
    assert len(adapter.update(Detections.empty())) == 0


def _confirmed_id(adapter: ByteTrackAdapter, x: float) -> int:
    """Feed one stationary person at `x` until it is a confirmed track; return its id."""
    for _ in range(10):
        tracks = adapter.update(_dets([_box(x, 200.0)], [Role.PLAYER]))
    assert len(tracks) == 1
    return int(tracks.track_ids[0])


def test_reset_clears_ids() -> None:
    adapter = ByteTrackAdapter(TrackingConfig(), fps=FPS)
    first = _confirmed_id(adapter, 100.0)
    # A second person elsewhere gets a new id, so the counter has moved past `first`.
    second = _confirmed_id(adapter, 600.0)
    assert second != first
    adapter.reset()
    # Without a reset the next new person would get a third id; after it, ids start over.
    assert _confirmed_id(adapter, 900.0) == first
