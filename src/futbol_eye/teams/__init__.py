"""Team assignment: crops, embedding protocols, clustering and goalkeepers."""

from futbol_eye.teams.clustering import TeamClusterer
from futbol_eye.teams.crops import sample_crops_per_track, torso_crop
from futbol_eye.teams.goalkeepers import assign_goalkeepers
from futbol_eye.teams.pca_reducer import PcaReducer
from futbol_eye.teams.protocols import Embedder, Reducer

__all__ = [
    "Embedder",
    "PcaReducer",
    "Reducer",
    "TeamClusterer",
    "assign_goalkeepers",
    "sample_crops_per_track",
    "torso_crop",
]
