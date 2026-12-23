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

## Training data

Both datasets are publicly available on Roboflow Universe under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Their frames come from the DFL Bundesliga
Data Shootout on Kaggle, whose data is marked "Competition-Use Only": the CC BY 4.0 licence covers the
annotations only. No training image is in this repository or next to the weights. See ADR 0002.

- Detector: [football-players-detection-3zvbc](https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc)
  by `roboflow-jvuqo`, version 20.
- Pitch keypoints: [football-field-detection-f07vi](https://universe.roboflow.com/roboflow-jvuqo/football-field-detection-f07vi)
  by `roboflow-jvuqo`, version 18.

## Models

- [Ultralytics YOLO26](https://github.com/ultralytics/ultralytics) (AGPL-3.0): `yolo26s.pt` and
  `yolo26n-pose.pt` are the base weights of the two published models, and `yolo26n.pt` is the COCO
  fallback detector.
- [google/siglip-base-patch16-224](https://huggingface.co/google/siglip-base-patch16-224)
  (Apache-2.0): embeds the shirt crops for the team assignment. It is used as published.

## Test fixture frames

- `tests/fixtures/frames/frame_1.jpg`, `frame_2.jpg`, `frame_3.jpg`: three frames (seek times
  300 s, 1500 s and 2100 s) of the Wikimedia Commons video
  [2.SNL - 19. krog - 2018-19 - Nafta 1903 4-0 (2-0) Beltinci - 1. polčas](https://commons.wikimedia.org/wiki/File:2.SNL_-_19._krog_-_2018-19_-_Nafta_1903_4-0_(2-0)_Beltinci_-_1._pol%C4%8Das.webm),
  by NK Nafta 1903, licensed
  [CC BY 3.0](https://creativecommons.org/licenses/by/3.0). The frames were taken from
  Commons' seek thumbnails (1280 x 720) and re-encoded as JPEG with OpenCV (quality 80 to 90,
  no other change). Attribution: "NK Nafta 1903".
  Commons licence review pending; re-check before publishing.

## Test fixture clip

- `tests/fixtures/e2e_clip.mp4`: a 3 s clip (1280 x 720, 25 fps, 75 frames, H.264, no audio) of
  the same Wikimedia Commons video as the fixture frames above,
  [2.SNL - 19. krog - 2018-19 - Nafta 1903 4-0 (2-0) Beltinci - 1. polčas](https://commons.wikimedia.org/wiki/File:2.SNL_-_19._krog_-_2018-19_-_Nafta_1903_4-0_(2-0)_Beltinci_-_1._pol%C4%8Das.webm),
  by NK Nafta 1903, licensed [CC BY 3.0](https://creativecommons.org/licenses/by/3.0).
  Original source: [YouTube](https://www.youtube.com/watch?v=326-Rb493a8). Changes made: cut from
  2100 s, scaled from 1440p to 720p, re-encoded with x264 (CRF 24), audio and metadata removed.
  Attribution: "NK Nafta 1903".
  On 2026-12-22 the YouTube source page still showed "Creative Commons Attribution license
  (reuse allowed)". Commons licence review pending; re-check before publishing.

## Demo clips

The public demo uses one 18 s segment of each of these four videos by NK Nafta 1903, licensed
[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). The list, with start times, is in
`demo/clips.yaml`. The segments are published as assets of the pre-release
[`demo-clips-v1`](https://github.com/francoMarini/futbol-eye/releases/tag/demo-clips-v1) of this
repository. Attribution: "NK Nafta 1903".

- `dob`: [2. SNL - 27. krog - Nafta 1903 0-0 (0-0) Roltek Dob - 1. polčas](https://commons.wikimedia.org/wiki/File:2._SNL_-_27._krog_-_Nafta_1903_0-0_(0-0)_Roltek_Dob_-_1._pol%C4%8Das.webm), by NK Nafta 1903, CC BY 3.0.
  Original source: [YouTube](https://www.youtube.com/watch?v=xZF-EBKvzBc).
- `ilirija`: [2. SNL - 30. krog - Nafta 1903 5-0 (2-0) Ilirija 1911 - 1. polčas](https://commons.wikimedia.org/wiki/File:2._SNL_-_30._krog_-_Nafta_1903_5-0_(2-0)_Ilirija_1911_-_1._pol%C4%8Das.webm), by NK Nafta 1903, CC BY 3.0.
  Original source: [YouTube](https://www.youtube.com/watch?v=BbCRZu0f708).
- `bravo`: [NK Bravo - NK Nafta 1903 2-1 - 1. polčas](https://commons.wikimedia.org/wiki/File:NK_Bravo_-_NK_Nafta_1903_2-1_-_1._pol%C4%8Das.webm), by NK Nafta 1903, CC BY 3.0.
  Original source: [YouTube](https://www.youtube.com/watch?v=MB7wPM7QOFg).
- `beltinci`: [2.SNL - 19. krog - 2018-19 - Nafta 1903 4-0 (2-0) Beltinci - 1. polčas](https://commons.wikimedia.org/wiki/File:2.SNL_-_19._krog_-_2018-19_-_Nafta_1903_4-0_(2-0)_Beltinci_-_1._pol%C4%8Das.webm), by NK Nafta 1903, CC BY 3.0.
  Original source: [YouTube](https://www.youtube.com/watch?v=326-Rb493a8).

`docs/assets/demo.gif`, the image in the README, is made from the `dob` segment: video by NK Nafta 1903,
[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), source linked above. Changes made: cut to
5.5 s, scaled down to 480 px wide, converted to a GIF at 10 frames per second, with the analysis drawn on
top.

Changes made to each published segment: cut to 18 s from the 720p version on Commons, re-encoded
with x264 (CRF 18), audio removed. In the demo, the analysis overlay is also drawn on top.
The segments and the GIF are published on the strength of the licence on YouTube: on 2026-12-22 each page showed
"Creative Commons Attribution license (reuse allowed)". On the same day the Commons licence review
was done for `ilirija` and `bravo` and still pending for `dob` and `beltinci`, with no deletion
request on either page. The two pending reviews were checked again on 2026-12-23, before the demo page
went online: still pending, no deletion request.
