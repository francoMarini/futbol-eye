# Architecture decision records

Each record gives the context, the decision and its consequences. Start a new one from
[the template](0000-template.md) and add it to this table.

| Number | Title | Decision | Status |
|---|---|---|---|
| 0001 | [License the code and weights under AGPL-3.0-only](0001-agpl-license.md) | The source code and the published model weights are licensed under AGPL-3.0-only. | Accepted |
| 0002 | [Training data provenance](0002-training-data-provenance.md) | The training data is called "publicly available", its origin is disclosed and only the weights are redistributed, never the images. | Accepted |
| 0003 | [Static Space for the public demo](0003-static-space.md) | The demo is a static page that shows clips analysed ahead of time. | Accepted |
| 0004 | [RQ on Redis with a shared-volume artifact store](0004-rq-redis-artifact-store.md) | Jobs run on RQ and Redis, each in a new process, and their files live on a volume shared by the API and the worker. | Accepted |
| 0005 | [Team assignment](0005-team-assignment.md) | Teams come from unsupervised clustering of torso crops, and a clear shirt colour overrides the cluster. | Accepted |
| 0006 | [Detection and tracking are separate steps](0006-detection-tracking-split.md) | The detector and the tracker sit behind separate interfaces, and the ball is chosen by a path search instead of being tracked. | Accepted |
| 0007 | [One detector at 1280 for all four classes](0007-single-detector-1280.md) | One YOLO26s model at input size 1280 finds players, goalkeepers, referees and the ball. | Accepted |
| 0008 | [Model weights from the Hugging Face Hub at pinned revisions](0008-weights-from-hub.md) | The worker downloads the weights from the Hub at commit SHAs pinned in the configuration. | Accepted |
| 0009 | [Homography gating and smoothing](0009-homography-gating-and-smoothing.md) | A homography is used only if it passes reliability checks, and it is then smoothed and briefly held through dropouts. | Accepted |
| 0010 | [Coverage threshold](0010-coverage-threshold.md) | CI requires 90% line and branch coverage, and only thin adapters around external libraries are left out. | Accepted |
| 0011 | [Unauthenticated API](0011-unauthenticated-api.md) | The API has no authentication and is only for local or private-network use. | Accepted |
| 0012 | [Pitch model off by default, and a demo without a radar](0012-pitch-model-off-by-default.md) | The pitch model is off by default, so the demo has no radar, heatmaps, speed or distance. | Accepted |
