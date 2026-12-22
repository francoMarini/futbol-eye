---
license: agpl-3.0
library_name: ultralytics
pipeline_tag: ${pipeline_tag}
tags:
${tags}
datasets:
${datasets}
---

# ${title}

${summary}

Part of [FutbolEye](${project_url}), which turns short broadcast
football clips into an annotated video, a summary and, with its experimental pitch model, a radar.

## Training

- Base model: `${base_model}`
- Image size: ${imgsz}
- Epochs: ${epochs} (early stopping patience ${patience})
- Batch size: ${batch}
- Seed: ${seed}
- Horizontal flip probability (`fliplr`): ${fliplr}
- Training run: ${wandb_url}

W&B logs scalar metrics only; no dataset images are uploaded.

## Intended use

The model detects players, goalkeepers, referees and the ball, or pitch keypoints, in broadcast football footage, for the FutbolEye pipeline. It is meant for portfolio and research use. Do not use it for betting, for surveillance of players, or for decisions about real people.

## Evaluation

Scores come from the held-out test split of the dataset below.

${metrics_section}

## Data

Trained on the Roboflow Universe dataset `${dataset_id}`, version ${dataset_version}, exported as `${dataset_format}`. The dataset is publicly available under CC BY 4.0.

Its frames come from the DFL Bundesliga Data Shootout on Kaggle, whose data is marked
"Competition-Use Only". The CC BY 4.0 licence covers the annotations and does not change the
terms of those frames. No images are redistributed here: this repository holds the weights only.
Anyone who needs the frames has to get them from the source.

## Limitations

- Broadcast footage only. Tactical and amateur camera setups were not tested.
- The dataset is small, so rare kits, lighting and camera angles may be handled poorly.
- There is no ground truth for speed, so speeds computed downstream are unvalidated estimates.

## Licence

The weights are released under AGPL-3.0 because Ultralytics is AGPL-3.0. If you run them in a
networked service, AGPL-3.0 requires you to offer that service's source to its users.
