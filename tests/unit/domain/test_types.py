import numpy as np
import pytest

from futbol_eye.domain import (
    Detections,
    HomographyStatus,
    Role,
    Tracks,
    VideoInfo,
    as_points,
    bottom_center,
)


def _dets() -> Detections:
    return Detections(
        xyxy=np.array([[0, 0, 10, 20], [5, 5, 15, 25], [1, 1, 2, 2]]),
        confidence=np.array([0.9, 0.8, 0.7]),
        roles=(Role.PLAYER, Role.BALL, Role.PLAYER),
    )


def _tracks() -> Tracks:
    return Tracks(
        xyxy=np.array([[0, 0, 10, 20], [5, 5, 15, 25]]),
        confidence=np.array([0.9, 0.8]),
        roles=(Role.PLAYER, Role.REFEREE),
        track_ids=np.array([3, 7]),
    )


def test_enum_values() -> None:
    assert Role.GOALKEEPER == "goalkeeper"
    assert {s.name for s in HomographyStatus} == {"RELIABLE", "HELD", "LOST"}


def test_dtypes_are_coerced() -> None:
    d = _dets()
    assert d.xyxy.dtype == np.float64
    assert d.confidence.dtype == np.float64
    assert _tracks().track_ids.dtype == np.int64


def test_detections_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="roles must have length"):
        Detections(np.zeros((2, 4)), np.zeros(2), (Role.PLAYER,))


def test_detections_bad_xyxy_shape_raises() -> None:
    with pytest.raises(ValueError, match="xyxy must have shape"):
        Detections(np.zeros((2, 3)), np.zeros(2), (Role.PLAYER, Role.PLAYER))


def test_detections_confidence_length_raises() -> None:
    with pytest.raises(ValueError, match="confidence must have shape"):
        Detections(np.zeros((2, 4)), np.zeros(3), (Role.PLAYER, Role.PLAYER))


def test_tracks_track_ids_length_raises() -> None:
    with pytest.raises(ValueError, match="track_ids must have shape"):
        Tracks(np.zeros((1, 4)), np.zeros(1), (Role.PLAYER,), np.array([1, 2]))


def test_len_and_filter() -> None:
    d = _dets()
    assert len(d) == 3
    kept = d.filter(np.array([True, False, True]))
    assert len(kept) == 2
    assert kept.roles == (Role.PLAYER, Role.PLAYER)
    np.testing.assert_array_equal(kept.confidence, [0.9, 0.7])


def test_filter_wrong_mask_length_raises() -> None:
    with pytest.raises(ValueError, match="mask must have shape"):
        _dets().filter(np.array([True, False]))


def test_of_roles_filters() -> None:
    d = _dets()
    assert len(d.of_roles(Role.PLAYER)) == 2
    assert len(d.of_roles(Role.PLAYER, Role.BALL)) == 3
    assert len(d.of_roles(Role.REFEREE)) == 0


def test_empty_has_zero_len() -> None:
    assert len(Detections.empty()) == 0
    t = Tracks.empty()
    assert len(t) == 0
    assert t.track_ids.shape == (0,)
    assert t.xyxy.shape == (0, 4)


def test_tracks_filter_and_of_roles_keep_ids() -> None:
    t = _tracks()
    sub = t.of_roles(Role.REFEREE)
    assert isinstance(sub, Tracks)
    np.testing.assert_array_equal(sub.track_ids, [7])
    assert len(t.filter(np.array([True, True]))) == 2


def test_bottom_center() -> None:
    out = bottom_center(np.array([[0.0, 0.0, 10.0, 20.0]]))
    np.testing.assert_array_equal(out, [[5.0, 20.0]])
    assert bottom_center(np.zeros((0, 4))).shape == (0, 2)


def test_video_info_duration() -> None:
    assert VideoInfo(fps=25.0, width=1280, height=720, n_frames=500).duration_s == 20.0


def test_xyxy_wrong_empty_shape_rejected() -> None:
    with pytest.raises(ValueError, match="xyxy must have shape"):
        Detections(np.zeros((3, 0)), np.zeros(3), (Role.PLAYER,) * 3)


def test_invalid_role_raises() -> None:
    with pytest.raises(ValueError, match="not a valid Role"):
        Detections(np.zeros((1, 4)), np.zeros(1), ("coach",))  # type: ignore[arg-type]


def test_role_strings_are_coerced() -> None:
    d = Detections(np.zeros((1, 4)), np.zeros(1), ("ball",))  # type: ignore[arg-type]
    assert d.roles == (Role.BALL,)


def test_input_arrays_are_copied() -> None:
    xyxy = np.zeros((1, 4))
    conf = np.zeros(1)
    ids = np.zeros(1, dtype=np.int64)
    t = Tracks(xyxy, conf, (Role.PLAYER,), ids)
    xyxy[0, 0] = conf[0] = ids[0] = 9
    assert t.xyxy[0, 0] == 0
    assert t.confidence[0] == 0
    assert t.track_ids[0] == 0


def test_identity_equality_and_hash() -> None:
    a, b = _dets(), _dets()
    assert a != b
    assert a == a  # noqa: PLR0124
    assert isinstance(hash(a), int)


def test_flat_empty_xyxy_is_reshaped() -> None:
    d = Detections(np.array([]), np.array([]), ())
    assert d.xyxy.shape == (0, 4)


@pytest.mark.parametrize("shape", [(2, 8), (3, 0), (4,)])
def test_bottom_center_rejects_bad_shape(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="xyxy must have shape"):
        bottom_center(np.zeros(shape))


def test_bottom_center_accepts_flat_empty() -> None:
    assert bottom_center(np.array([])).shape == (0, 2)


def test_as_points_validates_n_by_2() -> None:
    pts = as_points([[1, 2], [3, 4]], "pts")
    assert pts.dtype == np.float64
    assert pts.shape == (2, 2)
    assert as_points(np.zeros(0), "pts").shape == (0, 2)
    for bad in (np.zeros(4), np.zeros((2, 3)), np.zeros((1, 2, 2))):
        with pytest.raises(ValueError, match=r"pts must have shape \(N, 2\)"):
            as_points(bad, "pts")
