"""Unsupervised team clustering with per-track voting."""

from collections import Counter
from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray
from sklearn.cluster import KMeans

from futbol_eye.config import TeamsConfig
from futbol_eye.domain.types import FloatArray
from futbol_eye.teams.protocols import Embedder, Reducer

_FALLBACK_TEAM = 0
_DEFAULT_RTOL = TeamsConfig().degenerate_embedding_rtol


class TeamClusterer:
    """Cluster player tracks into teams from their torso crops.

    All crops are embedded and reduced together, KMeans labels each crop, and every track
    takes the majority label of its crops (ties go to the lowest label).

    Team labels are arbitrary: label 0 or 1 carries no meaning (not home/away, not left/right)
    and is only stable for a given seed and input on one machine. When the crops contain
    fewer distinct embeddings than `n_teams` (identical kits, a single track) every track gets
    team 0.
    """

    def __init__(
        self,
        embedder: Embedder,
        reducer: Reducer,
        n_teams: int,
        seed: int,
        *,
        degenerate_rtol: float = _DEFAULT_RTOL,
    ) -> None:
        if n_teams < 1:
            msg = f"n_teams must be >= 1, got {n_teams}"
            raise ValueError(msg)
        self._embedder = embedder
        self._reducer = reducer
        self._n_teams = n_teams
        self._seed = seed
        self._rtol = degenerate_rtol

    def fit_predict_tracks(
        self,
        crops_by_track: Mapping[int, Sequence[NDArray[np.uint8]]],
    ) -> dict[int, int]:
        """Return `{track_id: team}`.

        Empty crops are skipped. A track with no usable crop is left out of the result.
        """
        owners: list[int] = []
        crops: list[NDArray[np.uint8]] = []
        for track_id, track_crops in crops_by_track.items():
            for crop in track_crops:
                if crop.size > 0:
                    owners.append(track_id)
                    crops.append(crop)
        if not crops:
            return {}
        labels = self._crop_labels(crops)
        votes: dict[int, Counter[int]] = {}
        for track_id, label in zip(owners, labels, strict=True):
            votes.setdefault(track_id, Counter())[label] += 1
        return {
            track_id: min(counter, key=lambda lab: (-counter[lab], lab))
            for track_id, counter in votes.items()
        }

    def _crop_labels(self, crops: Sequence[NDArray[np.uint8]]) -> list[int]:
        if len(crops) < self._n_teams:
            return [_FALLBACK_TEAM] * len(crops)
        embeddings = self._embedder.embed(crops)
        if self._is_degenerate(embeddings):
            return [_FALLBACK_TEAM] * len(crops)
        reduced = self._reducer.fit_transform(embeddings)
        model = KMeans(n_clusters=self._n_teams, random_state=self._seed, n_init="auto")
        return [int(lab) for lab in model.fit_predict(reduced)]

    def _is_degenerate(self, embeddings: FloatArray) -> bool:
        """True when the raw embeddings cannot form `n_teams` distinct groups.

        Checked before reduction, because centring identical float rows leaves residuals
        around 1e-17 that exact comparison would see as distinct. Rows count as identical when
        every row is within `rtol * max(1, norm(mean))` of the mean.
        """
        if len(np.unique(embeddings, axis=0)) < self._n_teams:
            return True
        mean = embeddings.mean(axis=0)
        spread = float(np.linalg.norm(embeddings - mean, axis=1).max())
        return spread <= self._rtol * max(1.0, float(np.linalg.norm(mean)))
