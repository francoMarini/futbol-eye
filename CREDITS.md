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

## Test fixture frames

- `tests/fixtures/frames/frame_1.jpg`, `frame_2.jpg`, `frame_3.jpg`: three frames (seek times
  300 s, 1500 s and 2100 s) of the Wikimedia Commons video
  [2.SNL - 19. krog - 2018-19 - Nafta 1903 4-0 (2-0) Beltinci - 1. polčas](https://commons.wikimedia.org/wiki/File:2.SNL_-_19._krog_-_2018-19_-_Nafta_1903_4-0_(2-0)_Beltinci_-_1._pol%C4%8Das.webm),
  by NK Nafta 1903, licensed
  [CC BY 3.0](https://creativecommons.org/licenses/by/3.0). The frames were taken from
  Commons' seek thumbnails (1280 x 720) and re-encoded as JPEG with OpenCV (quality 80 to 90,
  no other change). Attribution: "NK Nafta 1903".
  Commons licence review pending; re-check before publishing.
