import numpy as np

from futbol_eye.pitch.model import NUM_KEYPOINTS, PitchModel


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


# Golden table, in metres, written out by hand. The keypoints and their order follow the
# Roboflow `football-field-detection` layout; the distances are the IFAB Law 1 markings for a
# 105 x 68 pitch (penalty box 16.5 x 40.32, goal box 5.5 x 18.32, centre circle r = 9.15,
# penalty spot 11). Row i is the Roboflow keypoint i + 1.
EXPECTED_KEYPOINTS = np.array(
    [
        [0.0, 0.0],
        [0.0, 13.84],
        [0.0, 24.84],
        [0.0, 43.16],
        [0.0, 54.16],
        [0.0, 68.0],
        [5.5, 24.84],
        [5.5, 43.16],
        [11.0, 34.0],
        [16.5, 13.84],
        [16.5, 24.84],
        [16.5, 43.16],
        [16.5, 54.16],
        [52.5, 0.0],
        [52.5, 24.85],
        [52.5, 43.15],
        [52.5, 68.0],
        [88.5, 13.84],
        [88.5, 24.84],
        [88.5, 43.16],
        [88.5, 54.16],
        [94.0, 34.0],
        [99.5, 24.84],
        [99.5, 43.16],
        [105.0, 0.0],
        [105.0, 13.84],
        [105.0, 24.84],
        [105.0, 43.16],
        [105.0, 54.16],
        [105.0, 68.0],
        [43.35, 34.0],
        [61.65, 34.0],
    ]
)

# Edges as 1-based vertex pairs, as listed upstream in roboflow/sports.
EXPECTED_EDGES_1_BASED = {
    (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (7, 8), (10, 11), (11, 12), (12, 13),
    (14, 15), (15, 16), (16, 17), (18, 19), (19, 20), (20, 21), (23, 24),
    (25, 26), (26, 27), (27, 28), (28, 29), (29, 30),
    (1, 14), (2, 10), (3, 7), (4, 8), (5, 13), (6, 17),
    (14, 25), (18, 26), (23, 27), (24, 28), (21, 29), (17, 30),
}  # fmt: skip


def test_keypoints_match_golden_table() -> None:
    np.testing.assert_allclose(PitchModel().keypoints(), EXPECTED_KEYPOINTS, atol=1e-9)


def test_lines_match_golden_edges() -> None:
    model = PitchModel()
    kp = model.keypoints()

    def index_of(point: np.ndarray) -> int:
        return int(np.flatnonzero(np.all(np.isclose(kp, point), axis=1))[0])

    edges = {(index_of(a) + 1, index_of(b) + 1) for a, b in model.lines()}
    assert edges == EXPECTED_EDGES_1_BASED


def test_contains_with_margin() -> None:
    model = PitchModel()
    pts = np.array([[0.0, 0.0], [105.0, 68.0], [-0.5, 10.0], [106.0, 10.0]])
    np.testing.assert_array_equal(model.contains(pts), [True, True, False, False])
    np.testing.assert_array_equal(model.contains(pts, margin_m=1.0), [True, True, True, True])
