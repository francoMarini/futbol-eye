"""UMAP reducer. Imports ``umap`` (``ml`` extra)."""

import umap

from futbol_eye.domain.types import FloatArray
from futbol_eye.teams.protocols import Reducer


class UmapReducer(Reducer):
    """`Reducer` backed by umap-learn.

    A fixed `random_state` makes the fit deterministic; umap then runs single-threaded.
    """

    def __init__(self, n_components: int, seed: int) -> None:
        if n_components < 1:
            msg = f"n_components must be >= 1, got {n_components}"
            raise ValueError(msg)
        self._umap = umap.UMAP(n_components=n_components, random_state=seed)
        self._fitted = False

    def fit_transform(self, x: FloatArray) -> FloatArray:
        out: FloatArray = self._umap.fit_transform(x)
        self._fitted = True
        return out

    def transform(self, x: FloatArray) -> FloatArray:
        if not self._fitted:
            msg = "UmapReducer.transform called before fit_transform"
            raise RuntimeError(msg)
        out: FloatArray = self._umap.transform(x)
        return out
