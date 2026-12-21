"""PCA reducer: the core, dependency-light `Reducer`."""

import numpy as np
from sklearn.decomposition import PCA

from futbol_eye.domain.types import FloatArray


class PcaReducer:
    """`Reducer` backed by scikit-learn PCA.

    `n_components` is clamped at fit time to `min(n_components, n_samples, n_features)`, so a
    clip with few crops does not crash.
    """

    def __init__(self, n_components: int, seed: int) -> None:
        if n_components < 1:
            msg = f"n_components must be >= 1, got {n_components}"
            raise ValueError(msg)
        self._n_components = n_components
        self._seed = seed
        self._pca: PCA | None = None

    def fit_transform(self, x: FloatArray) -> FloatArray:
        n_samples, n_features = x.shape
        n = min(self._n_components, n_samples, n_features)
        self._pca = PCA(n_components=n, random_state=self._seed)
        # Constant or single-row input makes sklearn divide 0 by 0 for the variance ratio.
        with np.errstate(invalid="ignore", divide="ignore"):
            out: FloatArray = self._pca.fit_transform(x)
        return out

    def transform(self, x: FloatArray) -> FloatArray:
        if self._pca is None:
            msg = "PcaReducer.transform called before fit_transform"
            raise RuntimeError(msg)
        out: FloatArray = self._pca.transform(x)
        return out
