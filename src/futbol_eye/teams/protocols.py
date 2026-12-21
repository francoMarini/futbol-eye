"""Protocols for the heavy parts of team assignment.

The SigLIP embedder and the UMAP reducer live in adapter modules behind these protocols, so
the clustering logic is tested in core with a fake embedder and `PcaReducer`.
"""

from collections.abc import Sequence
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from futbol_eye.domain.types import FloatArray


class Embedder(Protocol):
    def embed(self, crops: Sequence[NDArray[np.uint8]]) -> FloatArray:
        """Return one embedding row per crop, shape (N, D)."""
        ...


class Reducer(Protocol):
    def fit_transform(self, x: FloatArray) -> FloatArray:
        """Fit on `x` (N, D) and return the reduced rows (N, d)."""
        ...

    def transform(self, x: FloatArray) -> FloatArray:
        """Project `x` with the fitted reducer."""
        ...
