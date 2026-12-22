# FutbolEye — Design

- **Status:** Approved by the owner on 2026-12-21. Amended on 2026-12-22: the pitch model is off by
  default and the demo has no radar (owner decision, ADR 0012)
- **Date:** 2026-12-21
- **Owner:** Franco Marini (`francoMarini` on GitHub)
- **Repository (to be created in phase 2):** `github.com/francoMarini/futbol-eye`

## 1. Intent

FutbolEye (`futbol-eye`) is an open-source computer-vision system that analyses short clips of
televised football matches. It produces:

- an annotated video,
- an end-of-clip statistics summary,
- optionally, with the experimental pitch model, a 2D top-down pitch view (the "radar").

The project is a **portfolio piece** for a technical audience: recruiters, hiring managers,
senior engineers and tech leads arriving from LinkedIn. They judge it from the repository
first, so engineering quality matters more than a spectacular demo:

- clean structure,
- typed and readable code,
- thorough automated tests in CI,
- modern technology used for a real reason.

**Anti-goal:** anything added only for show, without a real purpose, counts as a failure.

## 2. Goals, non-goals, anti-goals

### Goals (v1)

1. **Detection.** A pipeline that detects players, goalkeepers, referees and the ball.
2. **Tracking.** People keep stable IDs over time.
3. **Teams.** Players are assigned to teams without supervision.
4. **Ball recovery.** Short gaps in ball detection are filled by interpolation.
5. **Pitch localisation (experimental, off by default).** A per-frame homography from the image to
   pitch metres.
6. **Metrics.** Possession and visible time. With the pitch model, also speed, distance and heatmaps.
7. **Rendering.** The annotated video and the statistics. With the pitch model, also the radar data
   and the heatmaps.
8. **Library and CLI.** `futbol_eye` is a typed Python library with a CLI.
9. **Service.** A FastAPI service plus RQ workers, run as one Docker image under docker compose.
10. **Reproducible training.** Training on Google Colab (free tier), with configs in files,
    W&B tracking and weights on Hugging Face Hub with model cards.
11. **Honest evaluation.** Real detection and keypoint metrics on the test split, reported in
    the README and the model cards.
12. **Public demo.** A Hugging Face Static Space showing four pre-processed clips.
13. **CI on GitHub Actions.** Lint, type check, tests with a coverage gate, Docker build and a
    compose-based end-to-end test, each with a status badge.

### Non-goals (v1, listed under "Roadmap" in the README)

- Event recognition (passes, possession changes as events).
- A virtual offside line.
- Jersey number recognition.
- An interactive timeline or clicking on a single player.
- Player re-identification or track stitching across occlusions and cuts.
- Kubernetes.
- Visitor uploads in the public demo.
- A public, internet-exposed API deployment.

### Anti-goals

- Overlaying ground truth on the demo. The demo shows predictions only.
- Claiming accuracy that has not been measured. In particular, nothing is claimed for speed or
  distance, which have no ground truth here.
- Calling the training data "open". See §4.1.
- Any dependency on a paid service or one that needs a credit card.
- Heavy training or inference on the owner's laptop.

## 3. Constraints

| Constraint | Consequence |
|---|---|
| Zero cost, no credit card | Training on Colab free, metrics on W&B free, Spaces on the free Static tier, CI on public-repo GitHub Actions, images on GHCR (free for public packages) |
| Owner laptop: Apple Silicon, 8 GB RAM, no Docker installed | Local work is limited to lint, type check and unit tests in a light `uv` environment (~300–400 MB). Docker and e2e run only in CI. Heavy dependencies are an optional extra (§6.2) |
| Demo clips must be openly licensed and republishable | Demo clips come from CC BY 3.0 and public-domain sources only (§4.2) |
| The demo shows predictions only, with no uploads | The Space is a static viewer of pre-computed results |
| Repository language | English for code, docs, UI, commits, ADRs and model cards. Conversation with the owner is in Italian |
| Current APIs must be checked against official docs | The facts below were verified on 2026-12-21. Re-check at implementation time |

### Facts verified on 2026-12-21 that change the original brief

1. **Hugging Face Spaces.** Free accounts can no longer create Docker or Gradio Spaces on CPU
   Basic, which now needs PRO. Static Spaces stay free. The demo is therefore a **Static
   Space** (§9).
2. **Ultralytics licence.** Ultralytics is AGPL-3.0 and treats trained models as AGPL-3.0, so
   the project and the published weights are **AGPL-3.0** (ADR).
3. **ByteTrack.** It was removed from `supervision` in 0.31. ByteTrack now lives in the
   separate `trackers` package (`ByteTrackTracker`, Apache-2.0, beta).
4. **`ViewTransformer`.** It is not part of `supervision`. It lives only in `roboflow/sports`.
   We write our own homography module.
5. **arq.** It is in maintenance-only mode. Rejected as the queue library.
6. **Video codec.** `cv2.VideoWriter` produces `mp4v`, which browsers do not play. Output video
   is encoded to H.264 with ffmpeg.
7. **CI runner.** A GitHub `ubuntu-latest` runner has 4 vCPU, 16 GB RAM and only 14 GB of
   disk. Docker and e2e jobs must use CPU-only torch and free disk space first.

## 4. Data and licensing

### 4.1 Training data: "publicly available", not "open" (owner decision)

| Model | Dataset | Version pin | Shown licence | Provenance |
|---|---|---|---|---|
| Detection (4 classes: `ball`, `goalkeeper`, `player`, `referee`) | Roboflow Universe `roboflow-jvuqo/football-players-detection-3zvbc` | Pin the exact version at implementation time (v20 was current on 2026-12-21: 298/49/25 images) | CC BY 4.0 (Roboflow's claim) | Frames from the Kaggle **DFL – Bundesliga Data Shootout** |
| Pitch keypoints (32 points) | Roboflow Universe `roboflow-jvuqo/football-field-detection-f07vi` | Pin at implementation time (v18 current: 255/34/28 images) | CC BY 4.0 (Roboflow's claim) | Frames from the DFL Kaggle competition |

**The provenance issue.** The DFL competition rules are "Competition-Use Only": data may be
used only for the competition and may not be redistributed. Roboflow's CC BY 4.0 label cannot
override those upstream terms. The owner chose to use these datasets anyway, on these
conditions:

- The README and model cards call the data **"publicly available"**, never "open data".
- An ADR documents the provenance chain and the risk.
- We **never redistribute** the datasets. They are downloaded from Roboflow at training time
  with the owner's free Roboflow API key.
- Model cards state the training data provenance.

### 4.2 Demo clips: four openly licensed clips (owner decision)

| # | Source | Licence | Notes |
|---|---|---|---|
| 1–4 | NK Nafta 1903 first-team matches of 2018-19 on Wikimedia Commons, from 4 different matches (category "Videos of association football in Slovenia") | CC BY 3.0, attribution "NK Nafta 1903" plus the source link | Mostly 1440p club recordings. The Commons licence review is pending: re-check before publishing. No youth matches: they show minors |

- **Format:** each clip is a 15–20 s segment at 720p, cut from the source.
- **Selection:** before final selection the builder looks at each candidate (Commons
  pages, preview frames) to confirm a broadcast-like elevated wide camera. The owner approves
  the final segment list.
- **What gets republished:** only the annotated outputs and the trimmed segments. The
  segments are assets of the pre-release `demo-clips-v1` of the repository, and `demo/clips.yaml`
  pins their sha256. The full source videos are neither committed nor downloaded by a workflow.
- **Credits:** each clip's licence URL and attribution string go in `CREDITS.md` and appear
  under each clip in the Space.
- **Excluded:** CC BY-SA sources (to avoid share-alike on outputs), DFL and SoccerNet footage
  (redistribution forbidden or under NDA), and stock sites (no "standalone redistribution").
- **Go/no-go checkpoint: failed on 2026-12-22.** The threshold was a reliable homography in at least
  60 % of a clip's frames. None of 19 matches reached it, and the best windows showed wrong pitch
  lines. The owner chose a demo without the radar (ADR 0012). The DVIDS match was dropped: it is
  played on an American football field.
- **Approval replaces the gate:** the owner looks at every rendered clip before it is published.
- **Known risk: domain shift.** The models train on Bundesliga TV broadcasts but run in the
  demo on lower-league club footage. The README states this limitation. Official metrics are
  the ones on the Roboflow test split.

### 4.3 Third-party models

| Model | Licence | Use |
|---|---|---|
| Ultralytics YOLO26 (`yolo26s.pt`, `yolo26n-pose.pt`, `yolo26n.pt`) | AGPL-3.0 | Base weights for fine-tuning. COCO `yolo26n.pt` is the e2e fallback detector before our weights exist |
| `google/siglip-base-patch16-224` | Apache-2.0 | Team-assignment embeddings (vision tower only) |

`CREDITS.md` lists every dataset, clip and model with its licence and URL.

## 5. Approaches considered

| Decision | Options considered | Chosen | Why |
|---|---|---|---|
| Training data | (A) Roboflow DFL-derived sets with an ADR · (B) build our own dataset from CC BY footage · (C) hybrid | **A** | Owner decision: owner time is the tightest constraint. Wording is changed to "publicly available" |
| Team assignment | Colour histograms + KMeans · SigLIP + UMAP + KMeans (Roboflow) · SigLIP + PCA + KMeans with a colour baseline | **SigLIP + UMAP + KMeans** | Owner preference for the established method. Seeds fixed, plus a per-track vote |
| Queue | RQ · arq · Celery | **RQ** | Active and simple. Sync workers suit CPU-bound jobs. arq is maintenance-only and Celery is oversized for one job type |
| Result storage | Redis + shared volume · MinIO/S3 · Postgres | **Redis (job state) + shared volume behind `ArtifactStore`** | No relational data. An extra service has no real need |
| Tracking | Ultralytics `model.track` · separate `trackers.ByteTrackTracker` | **Separate tracker** | Detection and tracking can be swapped and tested apart. The ball is not tracked |
| Ball detection | Single detector at 1280 · second ball-only model with slicing | **Single detector, YOLO26s at 1280** | Slicing costs 4–9× more on CPU. Gaps are covered by interpolation and ball recall is reported |
| Weights delivery | Baked into the image · downloaded from HF Hub at a pinned revision | **Download, pinned revision, cache volume** | Code and model lifecycles stay separate, and the image stays small |
| Demo hosting | Docker Space · Gradio Space · Static Space | **Static Space** | The only free option. It also gives full design control |
| Radar in the demo | Label footage and retrain · retrain only · no radar | **No radar** | The pitch model does not generalise to the demo footage (ADR 0012) |
| Demo rendering | Colab GPU · local · GitHub Actions `workflow_dispatch` | **GitHub Actions `render-demo`** | Proves the CPU path with the real image. Reproducible, with no Colab quota or laptop use |
| Task runner | Makefile · justfile | **Makefile** | Already present on macOS and on runners, so contributors install nothing extra |

## 6. Architecture

```mermaid
flowchart LR
  subgraph compose["docker compose (local / CI)"]
    api["api (FastAPI)"] -- enqueue --> redis[(Redis)]
    worker["worker × N (RQ)"] -- dequeue / status --> redis
    api -- read artifacts --> vol[(shared volume)]
    worker -- write artifacts --> vol
    worker -- pinned weights --> cache[(model cache volume)]
  end
  client["HTTP client / CLI"] --> api
  hub["Hugging Face Hub (weights)"] --> cache
  gha["GitHub Actions render-demo"] -- same image, CPU --> space["HF Static Space (pre-rendered clips)"]
```

- One multi-stage Docker image is shared by `api` and `worker`. Only the command differs.
  PyTorch is CPU-only.
- Redis uses the official image.
- Scaling is shown with `docker compose up --scale worker=3`.
- The image is built in CI and published to GHCR:
  - `:edge` and `:sha-<short>` from `main`;
  - `:vX.Y.Z` from SemVer tags.
- The Static Space never runs the API/worker stack. The README explains this with the diagram
  above.

### 6.1 Repository layout

```
futbol-eye/
├── src/futbol_eye/
│   ├── config.py            # pydantic-settings, all thresholds
│   ├── logging.py           # structlog JSON setup
│   ├── cli.py               # Typer: analyze, train, evaluate, publish, render-demo
│   ├── domain/              # typed dataclasses: Detection, Track, FrameResult, ClipStats…
│   ├── detection/           # Detector protocol + Ultralytics adapter
│   ├── tracking/            # Tracker protocol + trackers.ByteTrackTracker adapter
│   ├── teams/               # TeamClassifier: embedder protocol, SigLIP adapter, UMAP+KMeans, voting, GK resolution
│   ├── ball/                # most plausible path over all candidates, interpolation
│   ├── pitch/               # pitch model (32 kpts, 105×68 m), keypoint adapter, homography, quality, smoothing, scene cuts
│   ├── metrics/             # speed, distance, possession, heatmap
│   ├── render/              # annotators, possession bar, H.264 encoding, radar.json, heatmap.png, stats.json
│   ├── pipeline.py          # orchestrates steps 1–7, progress callback
│   ├── training/            # dataset download, train/resume, evaluate, model card, publish
│   ├── api/                 # FastAPI app, routes, schemas, problem+json errors
│   └── worker/              # RQ job entrypoint, ArtifactStore
├── tests/                   # unit/, api/, integration/, e2e/, fixtures/ (few frames, tiny/fake models)
├── configs/                 # train/detect.yaml, train/pitch.yaml, pipeline.yaml
├── notebooks/train_colab.ipynb
├── space/                   # static demo: index.html, css, js (viewer only)
├── docker/                  # Dockerfile (multi-stage)
├── docker-compose.yml
├── docs/adr/  docs/training.md  docs/superpowers/specs/
├── .github/workflows/       # ci.yml, docker.yml, e2e.yml, render-demo.yml, release.yml; dependabot.yml
├── Makefile  pyproject.toml  uv.lock  .python-version  .pre-commit-config.yaml
└── README.md  CONTRIBUTING.md  CREDITS.md  LICENSE (AGPL-3.0)  CODEOWNERS
```

This layout is a proposal. The builder may adjust module boundaries as long as the
protocols/adapters split holds.

### 6.2 Dependency groups

- **Core (always installed):** numpy, opencv-python-headless, scipy, scikit-learn, pydantic,
  pydantic-settings, structlog, typer, fastapi, uvicorn, rq, redis, supervision. Enough for
  every deterministic unit test and the API tests.
- **Extra `ml`:** torch (CPU wheels from the PyTorch index), ultralytics, transformers,
  umap-learn, trackers.
- **Extra `train`:** roboflow, wandb, huggingface_hub.
- **Dev group:** ruff, mypy, pytest, pytest-cov, hypothesis, pre-commit.
- **Space group:** Playwright, for the smoke test of the static page only.

Heavy modules are imported only inside adapters, so `import futbol_eye` and the core tests
work without the `ml` extra.

## 7. Pipeline (steps 1–7)

All thresholds live in a typed pipeline configuration, with no magic numbers in code. The
values below are initial defaults.

### 7.1 Detection

- **Model:** YOLO26s fine-tuned, `imgsz=1280`, with `predict` running per frame.
- **Input:** at most 30 s and at most 1080p. Input is downscaled to 720p for processing.

### 7.2 Tracking

- `trackers.ByteTrackTracker` runs on `player`, `goalkeeper` and `referee` detections only.
- Its thresholds (e.g. `high_conf_det_threshold`) come from config.
- It sits behind a `Tracker` protocol, so a fallback adapter can be swapped in.
- The package version is pinned.
- **Switched ids:** when two people cross, the tracker may carry an id over to the other person. A
  track is split where its shirt colour changes, right after pass 1, so every later step and every
  output sees only the split ids.
  - Pass 1 reads the kit colour (§7.3) of every tracked box in every frame.
  - Only the clip's kits vote: the two most common colours over the boxes not read as referee, and
    each colour worn by at least 1 s worth of the boxes read as referee and at least 10% of them.
  - The change point maximises the sum of the two sides' majority counts, with at least 0.6 s of
    voting boxes per side (ties: the earliest). The track is split there if the two majority colours
    differ and each covers at least 70% of its side. Each part is searched again.
  - The 0.6 s is not a strict minimum: up to 30% of a side may be in another kit, so a switch seen
    for about 0.42 s can still split, a few frames off.
  - The first part keeps the id, later parts get new ones. A part starts at its first voting box.
  - This is a heuristic tuned on six clips. It cannot see switches between two people of the same
    team, and can miss a switch near the end of a track or a visit to another person and back.
    A goalkeeper's shirt is normally not one of the clip's kits, so his boxes abstain and a switch
    between him and a player is not seen; the same holds for a referee whom the detector almost
    never reads as one.

### 7.3 Team assignment

- **Method:** the Roboflow approach. SigLIP vision embeddings of torso crops, then UMAP, then
  KMeans with k=2, all with fixed seeds.
- **Fitting:**
  - The model is fitted per clip on crops sampled from tracks (about 5 crops per track).
  - It then predicts per crop, and a **majority vote per track** gives each track a team.
- **Clear shirt colour:** the clustering can give a track another team on another machine, even with
  the same seed. After the kit colours are voted (see below), a player track whose most common
  shirt colour is one team's kit, in at least half of its boxes with a colour, takes that team.
  - The other tracks keep the team of the clustering, and so can still change between machines.
  - Nothing changes when a team's kit colour is unknown or both teams have the same one. A tie
    between colours counts as no colour.
  - It comes before the recovered referees and the goalkeepers.
- **Goalkeepers:** assigned to the team whose players' pitch centroid is nearest. This falls
  back to image-space centroids when the homography is unavailable.
- **Roles:** a track takes the majority of the detector's per-frame roles. Referee tracks are not
  clustered and have no team.
- **Recovered referees:** the detector reads some referees mostly as players. After team fitting, a
  player track becomes a referee when both hold:
  - its most common shirt colour is neither team's and covers at least half of its boxes with a
    colour, over all its frames (an empty crop has no colour and does not count);
  - at least 5% of its frames were read as referee, or a majority-referee track seen for at least
    1 s has the same most common colour.
  - Nothing changes when a team's kit colour is unknown or both teams have the same one. A tie
    between kit colours counts as no colour. Goalkeeper tracks never change.
  - A recovered referee is a referee in every output. The clusters and the kit vote are
    decided before, so the other players keep their team. Goalkeepers are assigned after, from
    the centroids of the remaining players.
  - This is a heuristic tuned on six clips. Known failure: a goalkeeper read as a player, in the
    referee's colour, becomes a referee.
- **Kit colour:** each team gets a named kit colour (black, white, red, orange, yellow, green,
  blue or purple).
  - Every torso crop of an outfield player votes with the median colour of its centre, mapped to
    the nearest name in HSV. The edge of the crop is left out: it holds grass and the head.
  - The most voted name wins. Goalkeepers do not vote. Which team is
    number 0 or 1 does not depend on it.
- **Tests:** an injected fake embedder makes CI deterministic and avoids the ~800 MB SigLIP
  download in unit tests.

### 7.4 Ball recovery

- **Candidates:** pass 1 keeps every `ball` detection of each frame. The most confident one is
  often a bright shoe, while the real ball is usually another candidate of the same frame.
- **Path:** after pass 1, dynamic programming picks at most one candidate per frame: the
  best-scoring path over each shot.
  - Confidence above 0.2 adds to the score. Image speed above 0.1 frame diagonals per second and
    skipped frames cost.
  - Two linked candidates are at most 1 s apart and at most 0.75 frame diagonals per second fast.
  - The path may break and start again elsewhere for a fixed cost.
  - Scores are weighted by the frame duration, so they do not depend on the frame rate.
  - It works in image space, with or without the pitch model. No link crosses a scene cut.
  - The settings were tuned on three clips and checked by eye on three others (ADR 0006).
- **Pitch position:** the chosen candidate, projected when there is a homography.
- **Gaps:** gaps of up to ~1 s are interpolated linearly in image space and in pitch space when
  available. Longer gaps stay empty, and so do gaps across a scene cut or across a place where
  the path breaks and starts again elsewhere.
- **Marking:** interpolated points are flagged `interpolated: true` in outputs, and the
  ball marker is dimmer on them.

### 7.5 Pitch localisation (experimental)

Off by default (`models.pitch_enabled`, ADR 0012). This section describes the behaviour when it is on.
When it is off the pipeline runs as in the degraded mode below for the whole clip, and leaves out
`radar.json` and `heatmap.png`.

- **Pitch model:** the 32 keypoints of the Roboflow pitch configuration, on a FIFA-standard
  105×68 m pitch. Real pitch dimensions may differ, and the README states this.
- **Keypoints:** YOLO26n-pose fine-tuned at 640, run on every frame. Points with confidence
  ≥ 0.5 are kept.
- **Homography:** needs at least 4 non-collinear points, then `cv2.findHomography` with RANSAC.
- **Quality gate:**
  - A fit passes only with at least 6 RANSAC inliers, inliers that are at least 60 % of the
    confident keypoints, and an RMS reprojection error over the inliers of at most 2 m.
  - 4 inliers are not enough: a homography fits any 4 points exactly, so the error is zero
    even when the points are wrong.
  - A frame that fails the gate is **unreliable**.
  - The last good homography is held for at most ~0.5 s, after which the homography is
    **lost**.
- **Smoothing:**
  - The four image corners are projected to the pitch.
  - Those four points are smoothed over time with a One Euro filter.
  - The homography is recomputed from them.
  - These four points are also the camera-view trapezoid on the radar.
- **Scene cuts:** detected by histogram difference. A cut resets smoothing and the hold
  timers.
- **Degraded mode:** with no reliable homography the pipeline still completes. Radar positions,
  speed and pitch-space metrics are omitted for those frames, and the job does not fail. This
  is a tested state.

### 7.6 Metrics

- **Player position:** the bottom-centre of the box, projected to the pitch.
- **Speed:**
  - Positions are smoothed over a ~1 s window and then differentiated.
  - Speed is **hidden** (an empty label) when any of these holds:
    - the track is younger than 1 s;
    - the homography is unreliable or lost within the window;
    - the box touches the frame edge;
    - the value is above 38 km/h.
- **Distance:** the sum of smoothed displacements over reliable segments only.
- **Max speed:** taken over shown (reliable) values only. Distance and max speed appear in the
  end-of-clip summary only, not on the video.
- **Possession:**
  - The nearest player within 1.5 m of the ball on the pitch gets it. Without a homography,
    a pixel threshold scaled by box height is used instead.
  - If no player is near, the last team keeps possession, but no player owns the ball in that
    frame.
  - Team percentages are computed over frames with assigned possession.
- **Per-track statistics (owner decision):**
  - Summary rows are **per track, not per real player**. There is no re-identification or
    track stitching in v1: a wrong merge would produce false numbers.
  - Only tracks visible for **≥ 3 s** (configurable) enter the summary.
  - The table is grouped by team and sorted by visible time.
  - The README explains that one row is one track, and the Roadmap lists re-ID and track
    stitching.
- **Heatmap:** a 2D histogram per team on pitch coordinates with Gaussian smoothing, built
  from reliable positions only.

### 7.7 Rendering and outputs

| Artifact | Content |
|---|---|
| `annotated.mp4` | H.264 via ffmpeg. Team-coloured boxes, track ID, speed label under each player (or empty), a triangle above the ball (dimmer where interpolated), a ring on the ground under the player who has the ball in that frame (none during a pass), and a possession bar |
| `radar.json` | Only with the pitch model. Per frame: timestamp, player positions (track ID, team, role), ball position with the interpolated flag, camera trapezoid, homography status. The team colours of `stats.json`. Schema versioned and validated with pydantic |
| `stats.json` | Per player: team, visible time, and distance and max speed (null without the pitch model). Per team: possession % and colour (`team_colors`, `#rrggbb`). Clip metadata, pipeline and model revisions |
| `heatmap.png` | Only with the pitch model. Per-team heatmaps on a pitch drawing |

**Colours:**

- Boxes, labels, the possessor ring and the possession bar use the team's colour: one display
  colour per kit colour name (§7.3), close to the shirt and readable on grass. Black kits are
  drawn light grey and green kits bright mint.
- If both teams get the same name, or a team has no crop, both use a fixed pair: blue for team 0
  and red for team 1.
- Referees are magenta, which no kit colour is drawn in.
- Label text is dark or light, whichever contrasts more with the box colour.

## 8. Service (API and workers)

### 8.1 API (FastAPI, prefix `/v1`, OpenAPI docs)

| Method | Path | Behaviour |
|---|---|---|
| `POST` | `/v1/jobs` | `multipart/form-data` video. Validates MIME, duration ≤ 30 s, resolution ≤ 1080p and size limit before enqueueing. Returns **202** `{job_id, status_url}`. Rejections return 413 or 422 |
| `GET` | `/v1/jobs/{id}` | `status` (`queued`, `running`, `succeeded`, `failed`), progress %, error, artifact links. Unknown IDs return 404 |
| `GET` | `/v1/jobs/{id}/artifacts/{name}` | Serves one of the four artifact names (an allow-list). User input is never used as a path |
| `DELETE` | `/v1/jobs/{id}` | Cancels a queued job, or deletes its results |
| `GET` | `/healthz`, `/readyz` | Liveness, and readiness including Redis |

- **Errors:** RFC 9457 `application/problem+json`.
- **No authentication** (owner decision). The API is meant for local or private-network use via
  compose and is never publicly exposed. Hardening is done through input limits and job
  timeouts.
- **ADR:** records what a public deployment would need: API keys, rate limiting and a reverse
  proxy.

### 8.2 Queue and storage

- **RQ on Redis:** a job timeout from config. Job state and progress live in Redis with a TTL
  of 24 h (configurable).
- **`ArtifactStore` protocol:** a local-filesystem implementation on the shared volume. Uploads
  and artifacts are deleted when the job TTL expires. An S3 implementation is possible later
  without pipeline changes.
- **Tests:** API and worker tests use `fakeredis` and/or RQ `is_async=False`.

### 8.3 Weights

- Weights are downloaded from HF Hub at worker start, at a repo and **commit SHA** pinned in
  config, into a shared cache volume.
- The download is public, so no token is needed.
- SigLIP is cached the same way.

## 9. Public demo (Static Space)

- **Stack:** a Hugging Face Space with `sdk: static`, written in plain HTML/CSS/JS with no
  framework and no build step. The source is in `space/`, and `render-demo` uploads it along
  with the outputs.
- **Layout:**
  - a clip selector with 4 clips and the licence/attribution under each;
  - the annotated video as the main element;
  - the summary: possession, and a table of tracks grouped by team with their visible time;
  - a note that possession is estimated from distances in the image.
- **Style:** a sober dark "sports broadcast graphics" look:
  - anthracite background;
  - team colours matching the annotated video, read from `team_colors` in `stats.json`;
  - tabular numerals in the stats;
  - no decorative animation.
- **Mockup gate:** before implementing the Space, the builder produces a visual mockup with
  fake data and the owner approves it.
- **The JS stays a thin player.** All metric logic stays in Python. One
  Playwright smoke test runs in CI: it loads the page with fixture data, checks that the
  clips, their attributions and the statistics appear, and that switching clip updates them.
- **README asset:** a GIF generated by `render-demo` with ffmpeg from one clip.

## 10. Training and evaluation

- **Configs:** `configs/train/detect.yaml` (YOLO26s, imgsz 1280) and `configs/train/pitch.yaml`
  (YOLO26n-pose, imgsz 640, `kpt_shape: [32, 3]`).
  - The pitch config sets a correct `flip_idx` for the 32-point layout, or disables `fliplr`.
    The builder decides which and documents it.
- **CLI:** `futbol-eye train {detect,pitch}`, `evaluate`, `publish`.
- **Training runs:**
  - Checkpoints go to a Google Drive project directory. Re-running resumes from the last
    checkpoint via Ultralytics `resume`, which handles Colab disconnects.
  - Metrics go to a **public** W&B project, linked from the README and the model cards.
- **Evaluation:** `evaluate` writes `metrics.json` on the pinned test split.
  - Detection: mAP50 and mAP50-95 per class, with ball recall singled out.
  - Pitch: keypoint mAP (OKS) and the mean homography reprojection error in metres.
- **Publishing:** `publish` pushes the weights, `metrics.json` and a model card generated from a
  template to HF Hub, under AGPL-3.0. It needs an explicit confirmation prompt.
  - The card covers data provenance (§4.1), metrics, intended use and limitations.
  - It goes through `humanizer`.
- **Notebook:** `notebooks/train_colab.ipynb` has three sections, "Detection", "Pitch
  keypoints" and "Evaluate & publish", each runnable alone.
  - The notebook contains no logic. It mounts Drive, clones the repo at a tag, installs
    `.[ml,train]`, reads secrets from **Colab Secrets** and calls the CLI.
  - **Every code cell is preceded by a markdown cell** explaining in detail what happens and
    why. These cells go through `humanizer` (owner request).
- **Step-by-step guide:** in `docs/training.md`.

## 11. CI/CD (GitHub Actions)

| Workflow | Jobs | Notes |
|---|---|---|
| `ci.yml` (PR + main) | `lint` (ruff check + format check), `typecheck` (mypy strict on `src/futbol_eye`), `test` (pytest + coverage gate), `test-py313` (the same tests on Python 3.13, which Colab runs, without the gate), `space` (Playwright smoke test of the demo page in Chromium) | Core deps only, plus Playwright in `space`. A badge per job |
| `docker.yml` | Build the multi-stage image. Push to GHCR on main (`:edge` and `:sha-<short>`); `release.yml` pushes the version tags | Free disk first. CPU-only torch |
| `e2e.yml` | Build the image, `docker compose up`, POST a ~3 s fixture clip, poll until `succeeded`, assert the artifacts exist and validate | HF cache in `actions/cache`. Uses our pinned detector, with the pitch model disabled as by default; only the integration tests load the pitch weights |
| `render-demo.yml` (`workflow_dispatch`) | Download the pinned segments from the pre-release `demo-clips-v1`, run the pipeline in the image of the same commit, generate the GIF and keep the site as an artifact. A second run with `publish_run` uploads that artifact to the Space | What is published is what the owner looked at. `HF_TOKEN` reaches only the upload step. Records the processing time per clip |
| `release.yml` (tags) | Publish the versioned image | — |
| Dependabot | uv, GitHub Actions, Docker, weekly | — |

- **Coverage gate: 90 % line + branch** on non-model code. Thin adapters around Ultralytics,
  SigLIP, UMAP and `trackers` are excluded explicitly in `pyproject.toml`, with a comment and
  an ADR.
- **Where the `ml` adapters are tested** *(builder's call)*:
  - `tests/integration/` (marker `integration`) runs **inside the built Docker image** as a step
    of `e2e.yml`. The image already holds the `ml` extra, so no second heavy install happens
    on the runner.
  - It uses tiny fixtures: a few frames, COCO `yolo26n`, and a small SigLIP/UMAP fit on a
    handful of crops.
  - `ci.yml` stays core-only and fast.
- **Team clustering split** *(builder's call)*:
  - The team-clustering wrapper depends on a `Reducer` protocol. Voting, KMeans, goalkeeper
    resolution and seeding are core code tested with a fake/PCA reducer.
  - Only the one-line UMAP adapter sits in `ml`.
  - The coverage gate therefore still measures the clustering logic.
- **Tests:**
  - Unit tests for all deterministic logic: homography maths, smoothing, interpolation,
    speed/distance, possession, clustering wrapper, drawing functions, schemas.
  - Hypothesis property tests where they fit, e.g. homography round-trips, interpolation
    bounds, and distance that never decreases.
  - Model-dependent tests use tiny fixtures (a few committed frames) and a fake or tiny model.
  - API tests cover every endpoint, the job lifecycle and the error cases.

## 12. Performance targets

- **Target:** at most 10 min for a 20 s, 720p clip on a 4-vCPU GitHub runner. The estimate is
  3–6 min.
- **Measurement:** `render-demo` measures the real time per clip, and the README reports the
  measured numbers.

## 13. Engineering practices

- **Tooling:** Python 3.12 for development and the Docker image (`.python-version`), with
  `requires-python = ">=3.12,<3.14"` so the package also installs on Colab, which moved to
  Python 3.13; CI runs the test suite on both versions. `src/` layout, managed with `uv`. Ruff for lint and format, mypy strict on the library, pre-commit
  hooks.
- **Config and logging:** pydantic-settings for configuration and structlog JSON for logging.
- **Secrets:** none in the repo. `ROBOFLOW_API_KEY`, `WANDB_API_KEY` and `HF_TOKEN` are passed
  only via Colab Secrets and GitHub secrets.
- **Git workflow:**
  - `main` is protected and requires green CI.
  - Each milestone gets a branch in a git worktree, small conventional commits and a PR.
  - Each PR gets a code review (`superpowers:requesting-code-review`) before merge.
- **Repo files:** Makefile targets `setup lint typecheck test cov docker e2e`, plus
  `CONTRIBUTING.md`, `CREDITS.md`, `LICENSE` (AGPL-3.0), `CODEOWNERS` and issue/PR templates.
- **Releases:** SemVer tags.
- **ADRs (`docs/adr/`)**, at least:
  1. Project licence AGPL-3.0, driven by Ultralytics.
  2. Training data provenance: "publicly available", not "open".
  3. Static Space instead of Docker/Gradio.
  4. RQ + Redis + shared-volume `ArtifactStore`.
  5. Team assignment: SigLIP + UMAP + KMeans, per-track voting.
  6. Detection and tracking split, with the ball not tracked.
  7. Single detector at 1280 instead of a ball-specific model with slicing.
  8. Weights from HF Hub at a pinned revision.
  9. Homography quality gating, corner-based smoothing and degraded mode.
  10. Coverage threshold and adapter exclusions.
  11. Unauthenticated API: scope and what public exposure would need.
  12. Pitch model off by default, and a demo without a radar.
- **README** (written in phase 3 with `create-readme`, then `humanizer`): the sections required
  by the brief, real metrics, honest limitations.
  - Single TV camera, so off-screen players are unseen and distances cover visible time only.
  - Domain shift on the demo clips.
  - The pitch model does not generalise to this footage, so it is off by default. The README tells
    how this was found.
  - Possession is estimated from image distances and has no ground truth.

## 14. Phases and milestones

The owner's brief defines the phases:

| Phase | What it covers |
|---|---|
| 0 | This interview and spec |
| 1 | Implementation plan (`superpowers:writing-plans`), approved by the owner |
| 2 | Development with git worktrees, TDD, subagent-driven execution, code review per milestone, verification before completion. The GitHub repo is created at the start of phase 2, after owner confirmation |
| 3 | README via `create-readme`, then `humanizer` on the README, the model cards and the Space description |

The implementation plan covers **phases 2 and 3 end to end**, up to the brief's definition of
done:
- all CI green, including compose e2e;
- both models on HF Hub with real metrics;
- the Space online with 4 licensed clips;
- the README complete and humanized;
- the ADRs written.

Milestones (one branch and PR each) are defined in the plan *(builder's call)*. Roughly:
1. scaffolding and CI;
2. deterministic core logic;
3. training CLI and notebook, which unblocks the owner's Colab runs early;
4. inference adapters and the pipeline;
5. API and worker;
6. Docker, compose and e2e;
7. render-demo and the Space;
8. README and ADR completion.

## 15. Owner (manual) steps

The plan will mark these explicitly.

1. Create free accounts on Roboflow, W&B and Hugging Face (no card needed) and generate the
   tokens.
2. Add `ROBOFLOW_API_KEY`, `WANDB_API_KEY` and `HF_TOKEN` to Colab Secrets. Add `HF_TOKEN` to
   GitHub repo secrets.
3. Run the Colab notebook: detection, pitch keypoints, then evaluate & publish (confirming the
   publish).
4. Create the Hugging Face Static Space, or approve its creation via the API with the owner's
   token.
5. Approve the visual mockup of the Space and the final demo clip segments.
6. Approve the GitHub repo creation and the branch protection settings.

## 16. Risks

| Risk | Mitigation |
|---|---|
| DFL provenance of the training data | "Publicly available" wording, ADR, no redistribution, disclosure in the model card |
| Domain shift hurts demo quality, especially keypoints on club footage | It happened: the pitch model is off by default and the demo has no radar (ADR 0012) |
| Commons licence review of the Nafta files still pending | Re-verify before publishing, and keep alternates from other Nafta matches |
| `trackers` is beta | Pinned version and the `Tracker` protocol for a quick adapter swap |
| Runner disk (14 GB) and image size | CPU-only torch, multi-stage image, disk cleanup step, model weights outside the image |
| Colab GPU limits or disconnects | Resumable runs on Drive, and two separate shorter runs |
| CPU time over target | Measured in `render-demo`. Tuning knobs in config (frame stride for SigLIP sampling, imgsz) |

## 17. Left to the builder

- Module boundaries inside `src/futbol_eye` (within §6.1's spirit).
- Exact pinned dataset versions and HF revisions.
- `flip_idx` versus disabling horizontal flip for pitch-keypoint training.
- Exact One Euro filter parameters, the RANSAC threshold, quality gate thresholds and colour
  palette, all set in config, tuned on fixtures and documented.
- The `radar.json` and `stats.json` field names, within the content in §7.7.
- Upload size limit and job timeout values.
