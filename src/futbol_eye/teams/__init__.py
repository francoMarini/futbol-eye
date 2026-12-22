"""Team assignment: crops, embedding protocols, clustering, goalkeepers and kit colours."""

from futbol_eye.teams.clustering import TeamClusterer
from futbol_eye.teams.crops import sample_crops_per_track, torso_crop
from futbol_eye.teams.goalkeepers import assign_goalkeepers
from futbol_eye.teams.kit_color import crop_kit_color, team_kit_colors
from futbol_eye.teams.pca_reducer import PcaReducer
from futbol_eye.teams.protocols import Embedder, Reducer

__all__ = [
    "Embedder",
    "PcaReducer",
    "Reducer",
    "TeamClusterer",
    "assign_goalkeepers",
    "crop_kit_color",
    "sample_crops_per_track",
    "team_kit_colors",
    "torso_crop",
]
