import numpy as np

from futbol_eye.pitch.model import (
    LEFT_PENALTY_BOX_BOTTOM_CORNER,
    LEFT_PENALTY_BOX_TOP_CORNER,
    LEFT_PENALTY_BOX_TOP_GOAL_LINE,
    NUM_KEYPOINTS,
    PENALTY_BOX_DEPTH_M,
    PENALTY_BOX_WIDTH_M,
    PitchModel,
)


def test_has_32_keypoints() -> None:
    kp = PitchModel().keypoints()
    assert kp.shape == (NUM_KEYPOINTS, 2) == (32, 2)


def test_keypoints_inside_pitch() -> None:
    kp = PitchModel().keypoints()
    assert kp[:, 0].min() >= 0.0
    assert kp[:, 0].max() <= 105.0
    assert kp[:, 1].min() >= 0.0
    assert kp[:, 1].max() <= 68.0


def test_flip_index_is_involution() -> None:
    flip = PitchModel().flip_index()
    assert all(flip[flip[i]] == i for i in range(len(flip)))


def test_flip_index_mirrors_points() -> None:
    model = PitchModel()
    kp = model.keypoints()
    flip = model.flip_index()
    for i, j in enumerate(flip):
        np.testing.assert_allclose(kp[j], (model.length_m - kp[i, 0], kp[i, 1]), atol=1e-9)


def test_penalty_box_dimensions() -> None:
    kp = PitchModel().keypoints()
    top = kp[LEFT_PENALTY_BOX_TOP_CORNER]
    bottom = kp[LEFT_PENALTY_BOX_BOTTOM_CORNER]
    goal_line = kp[LEFT_PENALTY_BOX_TOP_GOAL_LINE]
    assert abs(top[0] - goal_line[0] - 16.5) < 1e-9
    assert abs(bottom[1] - top[1] - 40.32) < 1e-9
    assert PENALTY_BOX_DEPTH_M == 16.5
    assert PENALTY_BOX_WIDTH_M == 40.32


def test_lines_are_segments_between_keypoints() -> None:
    model = PitchModel()
    kp = model.keypoints()
    lines = model.lines()
    assert len(lines) == 33
    for a, b in lines:
        assert any(np.allclose(a, p) for p in kp)
        assert any(np.allclose(b, p) for p in kp)


def test_contains_with_margin() -> None:
    model = PitchModel()
    pts = np.array([[0.0, 0.0], [105.0, 68.0], [-0.5, 10.0], [106.0, 10.0]])
    np.testing.assert_array_equal(model.contains(pts), [True, True, False, False])
    np.testing.assert_array_equal(model.contains(pts, margin_m=1.0), [True, True, True, True])
