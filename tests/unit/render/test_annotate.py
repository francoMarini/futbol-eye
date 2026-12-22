import numpy as np
import pytest

from futbol_eye.config import BgrColor, RenderConfig
from futbol_eye.domain.types import Role, Tracks
from futbol_eye.render.annotate import draw_frame, possession_bar_extents

CFG = RenderConfig()
TEAM_COLORS = (CFG.kit_colors_bgr.yellow, CFG.kit_colors_bgr.purple)
NO_BALL = np.full(2, np.nan)
BACKGROUND = 30


def _tracks(roles: tuple[Role, ...] = (Role.PLAYER,), box=(100.0, 50.0, 160.0, 150.0)) -> Tracks:
    n = len(roles)
    return Tracks(
        xyxy=np.array([box] * n),
        confidence=np.ones(n),
        roles=roles,
        track_ids=np.arange(1, n + 1),
    )


def _draw(  # noqa: PLR0913, PLR0917
    frame: np.ndarray,
    tracks: Tracks,
    teams: dict[int, int] | None = None,
    speeds: dict[int, float] | None = None,
    ball: np.ndarray = NO_BALL,
    interpolated: bool = False,
    owner: int | None = None,
    possession: dict[int, float] | None = None,
) -> np.ndarray:
    return draw_frame(
        frame,
        tracks,
        teams or {},
        speeds or {},
        ball,
        interpolated,
        owner,
        possession or {},
        TEAM_COLORS,
        CFG,
    )


def _frame(h: int = 360, w: int = 640, value: int = BACKGROUND) -> np.ndarray:
    return np.full((h, w, 3), value, dtype=np.uint8)


def _changed(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rows and columns of the pixels that differ between two images."""
    rows, cols = np.nonzero((a != b).any(axis=2))
    return rows, cols


def _is_color(img: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    return (img == np.array(color)).all(axis=2)


def test_draw_frame_does_not_mutate_input() -> None:
    frame = _frame()
    before = frame.copy()
    out = _draw(
        frame,
        _tracks(),
        {1: 0},
        {1: 10.0},
        ball=np.array([130.0, 145.0]),
        owner=1,
        possession={0: 0.5, 1: 0.5},
    )
    assert np.array_equal(frame, before)
    assert out is not frame
    assert not np.array_equal(out, before)


def test_box_drawn_in_team_colour() -> None:
    out = _draw(_frame(), _tracks(), {1: 1})
    # Left edge of the box, mid height. Team 1 colour is the second palette entry.
    assert tuple(out[100, 100]) == TEAM_COLORS[1]


def test_two_players_each_get_their_team_colour() -> None:
    tracks = Tracks(
        xyxy=np.array([[10.0, 10.0, 60.0, 110.0], [200.0, 10.0, 250.0, 110.0]]),
        confidence=np.ones(2),
        roles=(Role.PLAYER, Role.PLAYER),
        track_ids=np.array([1, 2]),
    )
    out = _draw(_frame(), tracks, {1: 0, 2: 1})
    assert tuple(out[60, 10]) == TEAM_COLORS[0]
    assert tuple(out[60, 200]) == TEAM_COLORS[1]
    swapped = _draw(_frame(), tracks, {1: 1, 2: 0})
    assert tuple(swapped[60, 10]) == TEAM_COLORS[1]
    assert tuple(swapped[60, 200]) == TEAM_COLORS[0]


def test_unknown_team_uses_referee_colour() -> None:
    out = _draw(_frame(), _tracks(), {})
    assert tuple(out[100, 100]) == CFG.referee_color_bgr


def test_referee_uses_referee_colour_even_with_team() -> None:
    out = _draw(_frame(), _tracks((Role.REFEREE,)), {1: 0})
    assert tuple(out[100, 100]) == CFG.referee_color_bgr


def test_ball_box_is_not_drawn_as_box() -> None:
    frame = _frame()
    out = _draw(frame, _tracks((Role.BALL,)), {1: 0})
    assert np.array_equal(out, frame)


def test_no_tracks_still_draws_possession() -> None:
    out = _draw(_frame(), Tracks.empty(), possession={0: 1.0})
    assert tuple(out[-1, 0]) == TEAM_COLORS[0]


def _speed_region(img: np.ndarray) -> np.ndarray:
    """Below the default box (bottom edge at y=150): where the speed label goes."""
    return img[152:200, 60:200]


def _id_region(img: np.ndarray) -> np.ndarray:
    """Above the default box (top edge at y=50): where the track-id label goes."""
    return img[0:48, 60:200]


def test_hidden_speed_draws_no_label() -> None:
    frame = _frame()
    hidden = _draw(frame, _tracks(), {1: 0}, {1: float("nan")})
    missing = _draw(frame, _tracks(), {1: 0}, {})
    shown = _draw(frame, _tracks(), {1: 0}, {1: 12.5})
    assert np.array_equal(_speed_region(hidden), _speed_region(frame))
    assert np.array_equal(_speed_region(missing), _speed_region(frame))
    assert not np.array_equal(_speed_region(shown), _speed_region(frame))


@pytest.mark.parametrize("speeds", [{}, {1: float("nan")}, {1: 12.5}])
def test_track_id_is_always_drawn_above_the_box(speeds: dict[int, float]) -> None:
    frame = _frame()
    out = _draw(frame, _tracks(), {1: 0}, speeds)
    assert not np.array_equal(_id_region(out), _id_region(frame))


def test_track_id_label_shows_the_id() -> None:
    def with_id(track_id: int) -> np.ndarray:
        tracks = Tracks(
            xyxy=np.array([[100.0, 50.0, 160.0, 150.0]]),
            confidence=np.ones(1),
            roles=(Role.PLAYER,),
            track_ids=np.array([track_id]),
        )
        return _id_region(_draw(_frame(), tracks, {track_id: 0}))

    assert not np.array_equal(with_id(1), with_id(7))
    assert np.array_equal(with_id(7), with_id(7))


def test_referee_and_unassigned_tracks_get_an_id_label() -> None:
    frame = _frame()
    for roles, teams in (((Role.REFEREE,), {1: 0}), ((Role.PLAYER,), {})):
        out = _draw(frame, _tracks(roles), teams)
        assert not np.array_equal(_id_region(out), _id_region(frame))


def test_label_text_is_dark_on_a_light_box_and_light_on_a_dark_one() -> None:
    def brightness(color: BgrColor) -> tuple[int, int]:
        """Darkest and brightest value in the id label drawn on a box of `color`."""
        colors = (color, color)
        out = draw_frame(_frame(), _tracks(), {1: 0}, {}, NO_BALL, False, None, {}, colors, CFG)
        label = out[36:48, 124:136]  # inside the label, clear of its edges
        return int(label.min()), int(label.max())

    assert brightness((245, 245, 245))[0] < 100
    assert brightness((90, 90, 90))[1] > 200


def test_label_only_for_tracks_with_speed() -> None:
    tracks = Tracks(
        xyxy=np.array([[10.0, 10.0, 50.0, 90.0], [200.0, 10.0, 240.0, 90.0]]),
        confidence=np.ones(2),
        roles=(Role.PLAYER, Role.PLAYER),
        track_ids=np.array([1, 2]),
    )
    out = _draw(_frame(), tracks, {1: 0, 2: 1}, {2: 9.0})
    base = _draw(_frame(), tracks, {1: 0, 2: 1})
    assert np.array_equal(out[92:140, 0:100], base[92:140, 0:100])
    assert not np.array_equal(out[92:140, 180:260], base[92:140, 180:260])


@pytest.mark.parametrize(("h", "w"), [(320, 240), (240, 320), (640, 360), (360, 640)])
def test_possession_bar_fits_small_frame(h: int, w: int) -> None:
    frame = _frame(h, w)
    out = _draw(frame, Tracks.empty(), possession={0: 0.5, 1: 0.5})
    changed_rows = np.flatnonzero((out != frame).any(axis=(1, 2)))
    assert changed_rows.max() == h - 1
    bar_h = len(changed_rows)
    assert 1 <= bar_h <= round(h * CFG.possession_bar_height_fraction) + 1
    assert out.shape == frame.shape
    # Bar spans the full width.
    assert (out[-1] != frame[-1]).any(axis=1).all()


def test_possession_bar_proportional() -> None:
    frame = _frame(360, 640)
    out = _draw(frame, Tracks.empty(), possession={0: 0.6, 1: 0.4})
    row = out[-1]
    w0 = int((row == np.array(TEAM_COLORS[0])).all(axis=1).sum())
    w1 = int((row == np.array(TEAM_COLORS[1])).all(axis=1).sum())
    assert w0 + w1 == 640
    assert abs(w0 / w1 - 0.6 / 0.4) < 0.02
    assert abs(w0 - 640 * 0.6) <= 1


def test_possession_extents_empty_cases() -> None:
    assert possession_bar_extents(100, {}, 2) == []
    assert possession_bar_extents(100, {0: 0.0, 1: 0.0}, 2) == []
    assert possession_bar_extents(100, {0: 1.0}, 2) == [(0, 100), (100, 100)]


def test_ball_marker_points_down_at_the_ball_without_covering_it() -> None:
    frame = _frame(720, 1280)
    out = _draw(frame, Tracks.empty(), ball=np.array([400.0, 300.0]))
    rows, cols = _changed(out, frame)
    ball_radius = 6  # the largest ball seen at this height is about 12 px wide
    assert rows.max() < 300 - ball_radius
    assert rows.max() > 300 - 4 * ball_radius
    assert (cols.min() + cols.max()) / 2 == pytest.approx(400, abs=1)
    # Wide at the top, a tip at the bottom.
    fill = _is_color(out, CFG.ball_color_bgr).sum(axis=1)
    filled = np.flatnonzero(fill)
    assert fill[filled[0]] > fill[filled[-1]]


@pytest.mark.parametrize("value", [BACKGROUND, 255])
def test_ball_marker_has_a_dark_outline(value: int) -> None:
    frame = _frame(720, 1280, value)
    out = _draw(frame, Tracks.empty(), ball=np.array([400.0, 300.0]))
    assert _is_color(out, CFG.ball_outline_color_bgr).any()


def test_interpolated_ball_marker_is_dimmer() -> None:
    frame = _frame(720, 1280)
    ball = np.array([400.0, 300.0])
    seen = _draw(frame, Tracks.empty(), ball=ball)
    guessed = _draw(frame, Tracks.empty(), ball=ball, interpolated=True)
    fill = _is_color(seen, CFG.ball_color_bgr)
    assert fill.any()
    assert guessed[fill].mean() < 0.75 * seen[fill].mean()
    assert guessed[fill].mean() > BACKGROUND
    # Same place and size, other colour.
    for a, b in zip(_changed(seen, frame), _changed(guessed, frame), strict=True):
        assert (a.min(), a.max()) == (b.min(), b.max())


@pytest.mark.parametrize("ball", [(np.nan, np.nan), (np.nan, 50.0), (50.0, np.nan)])
@pytest.mark.parametrize("interpolated", [False, True])
def test_missing_ball_changes_no_pixel(ball: tuple[float, float], interpolated: bool) -> None:
    frame = _frame()
    out = _draw(frame, Tracks.empty(), ball=np.array(ball), interpolated=interpolated)
    assert np.array_equal(out, frame)


@pytest.mark.parametrize(("h", "w"), [(720, 1280), (240, 320), (640, 360), (16, 16)])
@pytest.mark.parametrize("fx", [0.0, 1.0])
@pytest.mark.parametrize("fy", [0.0, 1.0])
def test_ball_at_a_frame_corner_does_not_raise(h: int, w: int, fx: float, fy: float) -> None:
    out = _draw(_frame(h, w), Tracks.empty(), ball=np.array([fx * w, fy * h]))
    assert out.shape == (h, w, 3)


@pytest.mark.parametrize("shape", [(0,), (4,), (1, 2)])
def test_ball_must_be_one_point(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"ball_xy must have shape \(2,\)"):
        _draw(_frame(), Tracks.empty(), ball=np.zeros(shape))


@pytest.mark.parametrize(
    ("role", "teams", "color"),
    [
        (Role.PLAYER, {1: 0}, TEAM_COLORS[0]),
        (Role.GOALKEEPER, {1: 1}, TEAM_COLORS[1]),
        (Role.PLAYER, {}, CFG.referee_color_bgr),
    ],
)
def test_ring_lies_at_the_owners_feet_in_the_box_colour(
    role: Role, teams: dict[int, int], color: tuple[int, int, int]
) -> None:
    tracks = _tracks((role,))  # feet at (130, 150), box 60 px wide
    base = _draw(_frame(720, 1280), tracks, teams)
    out = _draw(_frame(720, 1280), tracks, teams, owner=1)
    rows, cols = _changed(out, base)
    assert (cols.min() + cols.max()) / 2 == pytest.approx(130, abs=1)
    width, height = np.ptp(cols), np.ptp(rows)
    assert 60 < width < 2 * 60 + 10
    assert height < width / 2  # flat, so it reads as lying on the ground
    assert rows.min() < 150 < rows.max()
    assert _is_color(out[155:], color).any()


def test_ring_width_follows_the_box_width() -> None:
    def width(x2: float) -> int:
        tracks = _tracks(box=(100.0, 50.0, x2, 150.0))
        base = _draw(_frame(720, 1280), tracks, {1: 0})
        _, cols = _changed(_draw(_frame(720, 1280), tracks, {1: 0}, owner=1), base)
        return int(np.ptp(cols))

    assert width(180.0) == pytest.approx(2 * width(140.0), abs=6)


@pytest.mark.parametrize("owner", [None, 99])
def test_no_ring_without_an_owner_in_the_frame(owner: int | None) -> None:
    base = _draw(_frame(), _tracks(), {1: 0})
    assert np.array_equal(_draw(_frame(), _tracks(), {1: 0}, owner=owner), base)
    empty = _draw(_frame(), Tracks.empty(), owner=owner)
    assert np.array_equal(empty, _frame())


def test_ring_is_under_every_box_and_label() -> None:
    tracks = Tracks(
        xyxy=np.array([[100.0, 50.0, 160.0, 150.0], [165.0, 80.0, 225.0, 180.0]]),
        confidence=np.ones(2),
        roles=(Role.PLAYER, Role.PLAYER),
        track_ids=np.array([1, 2]),
    )
    speeds = {1: 12.5, 2: 9.0}
    base = _draw(_frame(720, 1280), tracks, {1: 0, 2: 1}, speeds)
    out = _draw(_frame(720, 1280), tracks, {1: 0, 2: 1}, speeds, owner=1)
    assert not np.array_equal(out, base)
    drawn = (base != BACKGROUND).any(axis=2)
    assert np.array_equal(out[drawn], base[drawn])


@pytest.mark.parametrize(("h", "w"), [(240, 320), (640, 360)])
def test_marker_and_ring_scale_to_small_and_portrait_frames(h: int, w: int) -> None:
    tracks = _tracks(box=(100.0, 50.0, 120.0, 100.0))
    base = _draw(_frame(h, w), tracks, {1: 0})
    ring = _changed(_draw(_frame(h, w), tracks, {1: 0}, owner=1), base)
    assert len(ring[0]) > 0
    out = _draw(_frame(h, w), Tracks.empty(), ball=np.array([200.0, 100.0]))
    big = _draw(_frame(720, 1280), Tracks.empty(), ball=np.array([200.0, 100.0]))
    marker = np.ptp(_changed(out, _frame(h, w))[1])
    reference = np.ptp(_changed(big, _frame(720, 1280))[1])
    # Whole pixels and a minimum outline width leave a few pixels of slack.
    assert marker == pytest.approx(reference * h / 720, abs=4)


@pytest.mark.parametrize(
    "box", [(0.0, 200.0, 40.0, 360.0), (600.0, 0.0, 640.0, 20.0), (50.0, 50.0, 50.0, 50.0)]
)
def test_ring_at_the_frame_edge_does_not_raise(box: tuple[float, float, float, float]) -> None:
    out = _draw(_frame(), _tracks(box=box), {1: 0}, owner=1)
    assert out.shape == (360, 640, 3)


def test_rejects_non_bgr_uint8_frame() -> None:
    with pytest.raises(ValueError, match="uint8"):
        _draw(np.zeros((10, 10), dtype=np.uint8), Tracks.empty())
    with pytest.raises(ValueError, match="uint8"):
        _draw(np.zeros((10, 10, 3), dtype=np.float32), Tracks.empty())
