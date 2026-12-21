from collections.abc import Sequence

import numpy as np
import pytest
from numpy.typing import NDArray

from futbol_eye.config import TeamsConfig
from futbol_eye.domain.types import FloatArray
from futbol_eye.teams.clustering import TeamClusterer
from futbol_eye.teams.pca_reducer import PcaReducer


class FakeEmbedder:
    """Embeds each crop as its mean RGB."""

    def embed(self, crops: Sequence[NDArray[np.uint8]]) -> FloatArray:
        return np.stack([c.reshape(-1, 3).mean(axis=0) for c in crops]).astype(np.float64)


def solid(rgb: tuple[int, int, int], size: int = 4) -> NDArray[np.uint8]:
    out = np.empty((size, size, 3), dtype=np.uint8)
    out[:] = rgb
    return out


RED = (220, 20, 20)
BLUE = (20, 20, 220)


def _clusterer(n_teams: int = 2, seed: int = 0) -> TeamClusterer:
    return TeamClusterer(FakeEmbedder(), PcaReducer(2, seed), n_teams=n_teams, seed=seed)


def _kits() -> dict[int, list[np.ndarray]]:
    return {
        1: [solid(RED)] * 3,
        2: [solid(RED)] * 3,
        3: [solid(BLUE)] * 3,
        4: [solid(BLUE)] * 3,
    }


def test_two_kit_colours_form_two_teams() -> None:
    teams = _clusterer().fit_predict_tracks(_kits())
    assert teams[1] == teams[2]
    assert teams[3] == teams[4]
    assert teams[1] != teams[3]
    assert set(teams.values()) == {0, 1}


def test_majority_vote_overrides_minority_crops() -> None:
    crops = _kits()
    crops[5] = [solid(RED)] * 4 + [solid(BLUE)]
    teams = _clusterer().fit_predict_tracks(crops)
    assert teams[5] == teams[1]


def test_vote_tie_goes_to_lowest_label() -> None:
    crops = {1: [solid(RED)] * 3, 2: [solid(BLUE)] * 3, 3: [solid(RED), solid(BLUE)]}
    teams = _clusterer().fit_predict_tracks(crops)
    assert teams[3] == 0


def test_deterministic_with_seed() -> None:
    assert _clusterer(seed=3).fit_predict_tracks(_kits()) == _clusterer(seed=3).fit_predict_tracks(
        _kits()
    )


def test_fit_with_fewer_tracks_than_teams() -> None:
    assert _clusterer().fit_predict_tracks({}) == {}
    assert _clusterer().fit_predict_tracks({7: [solid(RED)] * 3}) == {7: 0}


def test_identical_crops_do_not_crash() -> None:
    crops = {i: [solid(RED)] * 3 for i in range(6)}
    teams = _clusterer().fit_predict_tracks(crops)
    assert set(teams.values()) == {0}
    assert set(teams) == set(crops)


def test_tracks_without_crops_are_left_out() -> None:
    crops = _kits()
    crops[9] = []
    crops[10] = [np.empty((0, 0, 3), dtype=np.uint8)]
    teams = _clusterer().fit_predict_tracks(crops)
    assert 9 not in teams
    assert 10 not in teams
    assert set(teams) == {1, 2, 3, 4}


def test_only_empty_crops_gives_empty_result() -> None:
    assert _clusterer().fit_predict_tracks({1: []}) == {}


def test_rejects_invalid_n_teams() -> None:
    with pytest.raises(ValueError, match="n_teams"):
        _clusterer(n_teams=0)


def test_fewer_crops_than_teams_all_team_zero() -> None:
    teams = _clusterer(n_teams=3).fit_predict_tracks({1: [solid(RED)], 2: [solid(BLUE)]})
    assert teams == {1: 0, 2: 0}


class _ConstantEmbedder:
    def __init__(self, vector: FloatArray) -> None:
        self._vector = vector

    def embed(self, crops: Sequence[NDArray[np.uint8]]) -> FloatArray:
        return np.tile(self._vector, (len(crops), 1))


_CONSTANT_CASES = [
    (np.full(8, 0.1), (6, 7, 9)),
    (np.random.default_rng(5).normal(size=64), (6, 7, 9)),
    (np.full(768, 0.1, dtype=np.float32), (7, 9)),
    (np.random.default_rng(5).normal(size=768).astype(np.float32), (6, 7, 9)),
]
_CONSTANT_PARAMS = [
    pytest.param(vec, n, id=f"{vec.dtype}-{vec.size}-{n}tracks")
    for vec, counts in _CONSTANT_CASES
    for n in counts
]


@pytest.mark.parametrize(("vector", "n_tracks"), _CONSTANT_PARAMS)
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_constant_float_embeddings_give_team_zero(
    vector: FloatArray, n_tracks: int, seed: int
) -> None:
    # One crop per track: with more crops the per-track vote would hide a split.
    clusterer = TeamClusterer(_ConstantEmbedder(vector), PcaReducer(2, seed), 2, seed)
    crops = {i: [solid(RED)] for i in range(n_tracks)}
    assert set(clusterer.fit_predict_tracks(crops).values()) == {0}


def test_kits_still_split_with_float_embeddings() -> None:
    class Scaled:
        def embed(self, crops: Sequence[NDArray[np.uint8]]) -> FloatArray:
            return FakeEmbedder().embed(crops) / 255.0 * 0.1 + 0.3

    clusterer = TeamClusterer(Scaled(), PcaReducer(2, 0), 2, 0)
    teams = clusterer.fit_predict_tracks(_kits())
    assert teams[1] == teams[2] != teams[3] == teams[4]


def test_configured_rtol_changes_outcome_on_near_identical_set() -> None:
    class NearIdentical:
        def embed(self, crops: Sequence[NDArray[np.uint8]]) -> FloatArray:
            noise = np.random.default_rng(0).normal(scale=1e-4, size=(len(crops), 8))
            return np.full((len(crops), 8), 0.5) + noise

    crops = {i: [solid(RED)] for i in range(8)}
    default = TeamClusterer(NearIdentical(), PcaReducer(2, 0), 2, 0)
    assert len(set(default.fit_predict_tracks(crops).values())) == 2

    loose_rtol = TeamsConfig(degenerate_embedding_rtol=1e-2).degenerate_embedding_rtol
    loose = TeamClusterer(NearIdentical(), PcaReducer(2, 0), 2, 0, degenerate_rtol=loose_rtol)
    assert set(loose.fit_predict_tracks(crops).values()) == {0}
