# 0002. Training data provenance

## Status

Accepted

## Context

We train two models on Roboflow Universe datasets: a player and ball detector
(`roboflow-jvuqo/football-players-detection-3zvbc`) and a 32-keypoint pitch model
(`roboflow-jvuqo/football-field-detection-f07vi`). Both datasets carry the CC BY 4.0 licence.
Their frames come from the DFL Bundesliga Data Shootout on Kaggle, whose data is marked
"Competition-Use Only".

## Decision

- We call the training data "publicly available", never "open data". The CC BY 4.0 licence
  covers the annotations; it does not change the terms of the underlying frames.
- We never redistribute images. Only the trained weights are published, and the repository
  holds no frames or labels.
- Datasets are pinned by workspace, project and version in `configs/train/*.yaml` and are
  downloaded at training time with the owner's `ROBOFLOW_API_KEY`, read from the environment.
- The model cards disclose the provenance: the Universe datasets, the CC BY 4.0 attribution,
  and the DFL "Competition-Use Only" origin of the frames.
- Pitch flip augmentation: `fliplr` stays at the Ultralytics default 0.5. A horizontal image
  flip maps the pitch under `x -> length - x`, which is the permutation returned by
  `PitchModel.flip_index()` (the `flip_idx` written to the pose data file). The keypoint order
  was checked against roboflow/sports `sports/configs/soccer.py`. If a future dataset version
  changes the layout, set `fliplr: 0.0` in `configs/train/pitch.yaml`.
- Dataset versions were verified on Roboflow Universe on 2026-12-21 (v20 detect, v18 pitch).
  The export format string is `yolo26`, as used by Roboflow's notebook
  `roboflow/notebooks/notebooks/train-yolo26-object-detection-on-custom-dataset.ipynb`
  (`version.download("yolo26")`). `yolov8` stays accepted as a fallback.

- W&B logs scalar metrics only. Training runs with `plots=False`, so no dataset images are
  uploaded to the public W&B project.

## Consequences

Because the frames' terms are not ours to relax, the published weights are the only
redistributed artefact, and the model card carries the disclosure. A reader who needs the
images must obtain them from the source themselves.
