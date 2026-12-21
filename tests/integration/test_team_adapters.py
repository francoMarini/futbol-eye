from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from futbol_eye.config import Settings
from futbol_eye.domain.types import FloatArray

pytestmark = pytest.mark.integration

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("umap")
from futbol_eye.teams.clustering import TeamClusterer  # noqa: E402
from futbol_eye.teams.siglip import SiglipEmbedder  # noqa: E402
from futbol_eye.teams.umap_reducer import UmapReducer  # noqa: E402

CROP_SIZE = 64
NOISE_STD = 8.0
SIGLIP_DIM = 768
N_SHAPE_CROPS = 3
N_CROPS_PER_TRACK = 5
TRACKS_PER_KIT = 4
BGR_RED = (0, 0, 220)
BGR_BLUE = (220, 0, 0)


def _embedder(cache_dir: Path) -> SiglipEmbedder:
    models = Settings().models
    return SiglipEmbedder(
        repo=models.siglip_repo,
        revision=models.siglip_revision,
        cache_dir=cache_dir,
        batch_size=Settings().pipeline.teams.embed_batch_size,
    )


def _kit_crop(bgr: tuple[int, int, int], rng: np.random.Generator) -> NDArray[np.uint8]:
    base = np.full((CROP_SIZE, CROP_SIZE, 3), bgr, dtype=np.float64)
    noisy = base + rng.normal(0.0, NOISE_STD, base.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def test_siglip_embedding_shape(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    crops = [_kit_crop(BGR_RED, rng) for _ in range(N_SHAPE_CROPS)]
    out = _embedder(tmp_path).embed(crops)
    assert out.shape == (N_SHAPE_CROPS, SIGLIP_DIM)
    assert out.dtype == np.float64


def test_siglip_embeds_crops_one_or_three_px_tall(tmp_path: Path) -> None:
    # 1 and 3 are also valid channel counts: the channel axis must not be guessed.
    rng = np.random.default_rng(0)
    thin = [np.full((height, 8, 3), BGR_RED, dtype=np.uint8) for height in (1, 3)]
    crops = [_kit_crop(BGR_BLUE, rng), thin[0], _kit_crop(BGR_RED, rng), thin[1]]
    out = _embedder(tmp_path).embed(crops)
    assert out.shape == (len(crops), SIGLIP_DIM)
    assert np.isfinite(out).all()


def test_siglip_embedding_of_no_crops_is_empty(tmp_path: Path) -> None:
    assert _embedder(tmp_path).embed([]).shape == (0, SIGLIP_DIM)


def test_umap_reducer_deterministic() -> None:
    x: FloatArray = np.random.default_rng(0).normal(size=(40, 16))
    first = UmapReducer(n_components=3, seed=0).fit_transform(x)
    second = UmapReducer(n_components=3, seed=0).fit_transform(x)
    assert first.shape == (40, 3)
    np.testing.assert_allclose(first, second)


def test_umap_transform_before_fit_raises() -> None:
    with pytest.raises(RuntimeError, match="before fit_transform"):
        UmapReducer(n_components=3, seed=0).transform(np.zeros((2, 4)))


def test_clusterer_with_real_adapters_separates_two_synthetic_kits(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    teams = Settings().pipeline.teams
    crops_by_track = {
        track: [
            _kit_crop(BGR_RED if track < TRACKS_PER_KIT else BGR_BLUE, rng)
            for _ in range(N_CROPS_PER_TRACK)
        ]
        for track in range(2 * TRACKS_PER_KIT)
    }
    clusterer = TeamClusterer(
        embedder=_embedder(tmp_path),
        reducer=UmapReducer(n_components=teams.umap_n_components, seed=teams.seed),
        n_teams=teams.n_teams,
        seed=teams.seed,
    )
    result = clusterer.fit_predict_tracks(crops_by_track)
    red = {result[t] for t in range(TRACKS_PER_KIT)}
    blue = {result[t] for t in range(TRACKS_PER_KIT, 2 * TRACKS_PER_KIT)}
    assert len(red) == 1
    assert len(blue) == 1
    assert red != blue


@pytest.mark.parametrize("n_samples", [1, 2, 3, 4])
def test_umap_reducer_handles_very_few_samples(n_samples: int) -> None:
    n_components = Settings().pipeline.teams.umap_n_components
    x: FloatArray = np.random.default_rng(0).normal(size=(n_samples, 16))
    reducer = UmapReducer(n_components=n_components, seed=0)
    assert reducer.fit_transform(x).shape == (n_samples, n_components)
    assert reducer.transform(x).shape == (n_samples, n_components)


def test_clusterer_with_real_adapters_on_two_single_crop_tracks(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    teams = Settings().pipeline.teams
    clusterer = TeamClusterer(
        embedder=_embedder(tmp_path),
        reducer=UmapReducer(n_components=teams.umap_n_components, seed=teams.seed),
        n_teams=teams.n_teams,
        seed=teams.seed,
    )
    result = clusterer.fit_predict_tracks(
        {0: [_kit_crop(BGR_RED, rng)], 1: [_kit_crop(BGR_BLUE, rng)]}
    )
    assert set(result) == {0, 1}
