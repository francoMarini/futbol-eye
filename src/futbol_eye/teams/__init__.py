"""Team assignment: crops, embedding protocols, clustering, goalkeepers, kit colours and roles."""

from futbol_eye.teams.clustering import TeamClusterer
from futbol_eye.teams.crops import sample_crops_per_track, torso_crop
from futbol_eye.teams.goalkeepers import assign_goalkeepers
from futbol_eye.teams.kit_color import crop_kit_color, team_kit_colors
from futbol_eye.teams.pca_reducer import PcaReducer
from futbol_eye.teams.protocols import Embedder, Reducer
from futbol_eye.teams.roles import find_referees, teams_from_kits, track_roles

__all__ = [
    "Embedder",
    "PcaReducer",
    "Reducer",
    "TeamClusterer",
    "assign_goalkeepers",
    "crop_kit_color",
    "find_referees",
    "sample_crops_per_track",
    "team_kit_colors",
    "teams_from_kits",
    "torso_crop",
    "track_roles",
]
