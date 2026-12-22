"""UMAP reducer. Imports ``umap`` (``ml`` extra)."""

import warnings

import numpy as np
import umap

from futbol_eye.domain.types import FloatArray
from futbol_eye.teams.pca_reducer import PcaReducer
from futbol_eye.teams.protocols import Reducer

# umap warns when `random_state` forces `n_jobs` to 1; that is the intended, accepted trade-off.
_N_JOBS_WARNING = r"n_jobs value .* overridden to 1 by setting random_state"


class UmapReducer(Reducer):
    """`Reducer` backed by umap-learn.

    A fixed `random_state` makes the fit repeatable on one machine, not from one machine to
    another; umap then runs single-threaded.

    UMAP cannot build a meaningful embedding from very few rows: its spectral initialisation
    needs more than `n_components + 1` samples and its kNN graph needs `n_neighbors < N`.
    `n_neighbors` is therefore clamped to `N - 1` (never above umap's own default), and when
    `N <= n_components + 1` the reducer delegates both `fit_transform` and later `transform`
    calls to `PcaReducer`, zero-padding to `n_components` columns so the output width is stable.
    """

    def __init__(self, n_components: int, seed: int) -> None:
        if n_components < 1:
            msg = f"n_components must be >= 1, got {n_components}"
            raise ValueError(msg)
        self._n_components = n_components
        self._seed = seed
        self._default_n_neighbors = int(umap.UMAP().n_neighbors)
        self._umap: umap.UMAP | None = None
        self._pca: PcaReducer | None = None
        self._fitted = False

    def fit_transform(self, x: FloatArray) -> FloatArray:
        n_samples = x.shape[0]
        self._umap = None
        self._pca = None
        if n_samples <= self._n_components + 1:
            self._pca = PcaReducer(self._n_components, self._seed)
            out = self._pad(self._pca.fit_transform(x))
        else:
            self._umap = umap.UMAP(
                n_components=self._n_components,
                n_neighbors=min(self._default_n_neighbors, n_samples - 1),
                random_state=self._seed,
            )
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=_N_JOBS_WARNING, category=UserWarning)
                out = self._umap.fit_transform(x)
        self._fitted = True
        return out

    def transform(self, x: FloatArray) -> FloatArray:
        if not self._fitted:
            msg = "UmapReducer.transform called before fit_transform"
            raise RuntimeError(msg)
        if self._pca is not None:
            return self._pad(self._pca.transform(x))
        assert self._umap is not None  # reason: invariant of _fitted
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=_N_JOBS_WARNING, category=UserWarning)
            out: FloatArray = self._umap.transform(x)
        return out

    def _pad(self, x: FloatArray) -> FloatArray:
        missing = self._n_components - x.shape[1]
        if missing <= 0:
            return x
        return np.concatenate([x, np.zeros((x.shape[0], missing))], axis=1)
