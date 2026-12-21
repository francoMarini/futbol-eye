# Credits

## Third-party code and data

- [roboflow/sports](https://github.com/roboflow/sports) (MIT licence): the order and
  topology of the 32 pitch keypoints in `src/futbol_eye/pitch/model.py` follow
  `SoccerPitchConfiguration` in `sports/configs/soccer.py`, which matches the Roboflow
  `football-field-detection` dataset. Coordinates are recomputed in metres for a 105 x 68 m
  pitch; no code or numbers are copied.
- [roboflow/sports](https://github.com/roboflow/sports) (MIT licence): the team assignment
  approach in `src/futbol_eye/teams/` (embed torso crops, reduce, cluster with KMeans, then
  vote per track) follows the one shown in that project. See ADR 0005. No code is copied.
