# FutbolEye

[![lint](https://img.shields.io/github/check-runs/francoMarini/futbol-eye/main?nameFilter=lint&label=lint)](https://github.com/francoMarini/futbol-eye/actions/workflows/ci.yml?query=branch%3Amain)
[![typecheck](https://img.shields.io/github/check-runs/francoMarini/futbol-eye/main?nameFilter=typecheck&label=typecheck)](https://github.com/francoMarini/futbol-eye/actions/workflows/ci.yml?query=branch%3Amain)
[![test](https://img.shields.io/github/check-runs/francoMarini/futbol-eye/main?nameFilter=test&label=test)](https://github.com/francoMarini/futbol-eye/actions/workflows/ci.yml?query=branch%3Amain)
[![docker](https://img.shields.io/github/check-runs/francoMarini/futbol-eye/main?nameFilter=docker&label=docker)](https://github.com/francoMarini/futbol-eye/actions/workflows/docker.yml?query=branch%3Amain)
[![e2e](https://img.shields.io/github/check-runs/francoMarini/futbol-eye/main?nameFilter=e2e&label=e2e)](https://github.com/francoMarini/futbol-eye/actions/workflows/e2e.yml?query=branch%3Amain)
[![space](https://img.shields.io/github/check-runs/francoMarini/futbol-eye/main?nameFilter=space&label=space)](https://github.com/francoMarini/futbol-eye/actions/workflows/ci.yml?query=branch%3Amain)

FutbolEye turns a short football clip into an annotated video and a summary of who had the ball. It
is a typed Python library with a command line, an HTTP API and a job queue, and it runs on a CPU.

![Match clip with a box in the kit colour around each player, a magenta box around the referee and a white marker above the ball](docs/assets/demo.gif)

*[Nafta 1903 v Roltek Dob](https://commons.wikimedia.org/wiki/File:2._SNL_-_27._krog_-_Nafta_1903_0-0_(0-0)_Roltek_Dob_-_1._pol%C4%8Das.webm).
Footage by NK Nafta 1903,
[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), cut and shrunk, with the analysis drawn on
top.*

**[See the four demo clips](https://huggingface.co/spaces/FrankImLate/futbol-eye)**, then read
[what is wrong in them](#known-errors-of-the-demo-clip-by-clip).

[What it does](#what-it-does) · [Architecture](#architecture) · [Quickstart](#quickstart) ·
[API](#api) · [Training and evaluation](#training-and-evaluation) ·
[Processing time](#processing-time) · [Development](#development) · [Limitations](#limitations) ·
[Roadmap](#roadmap) · [Licences and credits](#licences-and-credits)

## What it does

1. A YOLO26s model, fine-tuned for this project, finds players, goalkeepers, referees and the ball in
   every frame.
2. ByteTrack links the people from frame to frame. A track is split where the shirt colour changes
   for good, because the tracker sometimes moves from one person to another when they cross.
3. The ball is chosen after the whole clip has been read. The most confident ball box in a frame is
   often a bright shoe, so dynamic programming picks the most plausible path through all the boxes.
   Short gaps are interpolated.
4. Shirt crops are embedded with SigLIP, reduced with UMAP and grouped into two teams with KMeans. A
   track whose shirt colour is clearly one team's kit goes to that team, whatever the grouping says.
5. The team whose player is nearest to the ball, and within reach of it, has possession until an
   opponent gets there.

Each run writes these files:

| File | Content |
|---|---|
| `annotated.mp4` | The clip with boxes in the kit colours, a marker above the ball, a ring under the player who has it and a possession bar |
| `stats.json` | Possession per team, seconds on screen per track, model revisions and processing time |
| `radar.json`, `heatmap.png` | Positions on the pitch. Written only with the experimental pitch model, which is [off by default](#the-pitch-model-is-off-by-default) |

## Architecture

```mermaid
flowchart LR
  client["HTTP client"] --> api
  subgraph compose["docker compose"]
    api["api (FastAPI)"] -- "enqueue, read status" --> redis[(Redis)]
    worker["worker x N (RQ)"] -- "take jobs, write status" --> redis
    api -- "uploads, downloads" --> files[(shared volume)]
    worker -- "reads clips, writes results" --> files
  end
  hub["Hugging Face Hub: pinned weights"] --> worker
  hub --> gha
  gha["GitHub Actions: render-demo"] -- "pre-rendered clips" --> space["Static Space"]
```

The public demo is a static page. Its clips are rendered ahead of time by a GitHub Actions workflow
that runs the same Docker image, so nothing is analysed when you open it. The API, the queue and the
workers run in Docker Compose on your machine.

Two choices shape the code:

- Torch, Ultralytics, SigLIP, UMAP and the tracker sit behind small protocols, in thin adapters. The
  geometry, ball path, possession and rendering code imports none of them, so its tests run without
  model weights.
- Every threshold is a typed setting in [`config.py`](src/futbol_eye/config.py), and can be changed
  with an environment variable or a YAML file.

The reasons behind these and other choices, with the options that were rejected, are in the
[design decisions](docs/adr/README.md).

## Quickstart

You need Docker with Compose 2.24 or later. The last command below starts Redis, the API and three
workers:

```bash
git clone https://github.com/francoMarini/futbol-eye.git
cd futbol-eye
docker compose up --detach --scale worker=3
```

The first start downloads the image from GHCR, and the workers then fetch the weights from the Hugging
Face Hub. No account or key is needed. Each worker analyses one clip at a time: more workers process
more clips in parallel, but do not make a single clip faster. On a small machine, leave out `--scale`.

`docker compose logs --follow worker` shows what the workers are doing. `docker compose down` stops
the stack, and `docker compose down --volumes` also deletes the results and the downloaded weights.
To change a setting, copy [`.env.example`](.env.example) to `.env`.

Compose runs the `edge` image, which is the last build of `main`. Set `IMAGE_TAG=v1.0.0` to run the
release instead.

> [!NOTE]
> The image is built for linux/amd64 only. An Apple Silicon Mac runs it under emulation.

To analyse one file without the service, install [uv](https://docs.astral.sh/uv/) and ffmpeg:

```bash
uv run --extra ml futbol-eye analyze clip.mp4 --out results
```

On a Linux machine without a desktop this also needs the X11 and OpenGL system libraries, which the
Docker image does without.

## API

Upload a clip. This example uses one of the demo segments, 18 s long:

```bash
curl -LO https://github.com/francoMarini/futbol-eye/releases/download/demo-clips-v1/dob.mp4
curl -F "file=@dob.mp4;type=video/mp4" http://127.0.0.1:8000/v1/jobs
```

The answer has a `job_id` and a `status_url`. Use the id to follow the job, download the results and
delete everything kept for it:

```bash
JOB=paste-the-id-here
curl http://127.0.0.1:8000/v1/jobs/$JOB
curl -O http://127.0.0.1:8000/v1/jobs/$JOB/artifacts/annotated.mp4
curl -O http://127.0.0.1:8000/v1/jobs/$JOB/artifacts/stats.json
curl -X DELETE http://127.0.0.1:8000/v1/jobs/$JOB
```

A job is `queued`, `running`, `succeeded` or `failed`, with a `progress` from 0 to 100. Once it
succeeds, `artifacts` lists the download links. Jobs and their files are deleted after 24 hours.

By default the API accepts MP4, MOV, WebM and MKV files of up to 100 MiB and 30 s, at most 1080 px on
the short side and with a constant frame rate. Anything else gets an `application/problem+json` error
that says why. `/healthz` and `/readyz` are the health probes, and the interactive documentation is
at <http://127.0.0.1:8000/docs>.

> [!WARNING]
> The API has no authentication and no rate limiting. Compose publishes it on 127.0.0.1 only. Do not
> expose it to the internet: [ADR 0011](docs/adr/0011-unauthenticated-api.md) lists what a public
> deployment would need.

## Training and evaluation

Both models were trained on Google Colab's free GPU tier with
[this notebook](notebooks/train_colab.ipynb), which calls `futbol-eye train`, `evaluate` and
`publish`. The [training guide](docs/training.md) covers every step. Logging the curves to Weights &
Biases is optional and was not used for the published models.

### Detector

[`FrankImLate/detector`](https://huggingface.co/FrankImLate/detector) is a YOLO26s model that runs at
1280 px. These are its scores on the test split of its dataset:

| Class | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|
| player | 0.989 | 0.765 | 0.969 | 0.986 |
| referee | 0.987 | 0.678 | 0.915 | 0.964 |
| goalkeeper | 0.931 | 0.693 | 0.914 | 0.895 |
| ball | 0.720 | 0.315 | 0.884 | 0.633 |
| **all** | **0.907** | **0.613** | | |

The test split has only 25 images, from the same Bundesliga footage as the training images. The
scores say little about other cameras and leagues, and there are no labels to score the demo clips
with. The ball is the weak class: the detector misses more than a third of the balls in the test
split. A second model for the ball or running on image slices might find more, at a higher CPU cost
([ADR 0007](docs/adr/0007-single-detector-1280.md)).

### Pitch keypoints

[`FrankImLate/pitch-keypoints`](https://huggingface.co/FrankImLate/pitch-keypoints) is a YOLO26n-pose
model that finds 32 points of the pitch, from which a homography gives positions in metres. On the 28
images of its test split it scores a pose mAP50 of 1.000 and a pose mAP50-95 of 0.866. It does not
work on the demo footage, so it is [off by default](#the-pitch-model-is-off-by-default).

### Training data

The two datasets are publicly available on Roboflow Universe under CC BY 4.0:
[players and ball](https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc)
(version 20) and
[pitch keypoints](https://universe.roboflow.com/roboflow-jvuqo/football-field-detection-f07vi)
(version 18). Their frames come from the DFL Bundesliga Data Shootout on Kaggle, whose data is marked
"Competition-Use Only". The CC BY 4.0 licence covers the annotations and does not change the terms of
the frames. This project publishes the trained weights and no training images
([ADR 0002](docs/adr/0002-training-data-provenance.md)).

## Processing time

Measured in the Docker image on a standard GitHub-hosted runner, without a GPU. Each clip is 18 s of
720p video at 25 frames per second, and the pitch model is off.

| Clip | First run | Run of the online demo |
|---|---|---|
| `dob` | 292 s | 151 s |
| `ilirija` | 285 s | 153 s |
| `bravo` | 272 s | 142 s |
| `beltinci` | 295 s | 161 s |

That is about 8 to 16 s of work per second of video. The two runs used different runners, and the
processor is the likely reason for the gap. The work grows with the number of frames. At the slower
speed a 30 s clip at 50 frames per second would take longer than the default job limit of 15 minutes,
which `FUTBOL_EYE_QUEUE__JOB_TIMEOUT_S` changes.

## Development

You need [uv](https://docs.astral.sh/uv/) and ffmpeg. The tests do not need the machine learning
packages.

```bash
make setup                  # install the dependencies and the pre-commit hooks
make lint typecheck cov     # ruff, mypy in strict mode, tests with coverage
```

CI fails below 90% coverage, lines and branches together. The adapters around external models and
services are left out of that figure. Each one is listed in [`pyproject.toml`](pyproject.toml) with
the reason ([ADR 0010](docs/adr/0010-coverage-threshold.md)).

| Tests | Marker | Where they run |
|---|---|---|
| Unit and API | none | Anywhere, with `make test` |
| Real models | `integration` | Inside the Docker image, in CI |
| Upload to result on the running stack | `e2e` | Docker Compose, with `make docker e2e` |
| Demo page | `space` | Chromium, through Playwright |

```text
src/futbol_eye/
  detection/ tracking/ teams/ ball/ pitch/   one package per analysis step
  metrics/ render/                           possession, summary, drawing, output files
  pipeline/                                  runs the steps in two passes over the clip
  api/ worker/                               FastAPI app, RQ jobs, artifact store
  training/ models/                          train, evaluate, publish; download pinned weights
  demo/                                      renders the clips of the demo
tests/       unit, api, integration, e2e, space
configs/     pipeline defaults and training settings
docker/      image and smoke test
space/       the static demo page
docs/        design decisions, training guide, specification
```

[CONTRIBUTING.md](CONTRIBUTING.md) has the workflow and the other commands.

## Limitations

### What the figures mean

- There is one TV camera. Players outside the picture are not seen, so time on screen is not time
  played. With the pitch model on, distances cover visible time only.
- Possession is an estimate from distances in the image, and there is no ground truth to check it
  against. A player can look close to the ball and be metres behind it.
- A row in the summary is a track, not a player. Someone who leaves the picture and comes back can get
  a new number, and everyone gets one after a camera cut. Tracks seen for less than 3 s are left out.
- Speed and distance need the pitch model, and have no ground truth either.

### Where it goes wrong

- The rules for teams, referees and track switches were tuned on six clips from one club's channel. No
  separate clips were kept to test them, so expect more errors on other footage.
- A ball marker drawn in grey is a guess between two detections. It can be away from the ball and give
  possession to the wrong team.
- A player can briefly have two boxes, or none.
- People and objects at the edge of the pitch, such as coaches, ball kids and corner flags, can be taken
  for players or referees.
- Two teams in similar kits are not separated by colour.
- A goalkeeper in the referee's colour is taken for a referee.
- A track that moves to another player of the same team is not noticed, nor is a switch close to the
  start or end of a track.
- Team grouping can vary between machines. In 12 runs (the four demo clips with three seeds each, on
  six CPU models) possession did not change. Among the tracks of 3 s or more, three in neither team's
  kit did change team, all in `beltinci`. Shorter tracks were not compared and can change too.

### Known errors of the demo, clip by clip

- `dob`: in the first 6 s the marker is often a guess away from the ball, so possession there can go to
  the wrong player or team. At 0.9 s a blue player has the ball and the ring is under a yellow one. In
  the first second some players have two boxes and two numbers, and a blue player on the ground
  has none. A coach on the touchline is counted as a blue player, and people in orange bibs beyond the
  far touchline are drawn as referees.
- `ilirija`: from about 12 s the marker is on a shoe or a guess, so possession at the end is unreliable.
  A corner flag and two ball kids are counted as yellow players. Around 10 s a yellow player is labelled
  blue.
- `bravo`: at about 1.8 s the marker jumps to a shoe while the ball is at the player's other foot. It is
  also lost for moments in long passes. A blue player is labelled yellow for about the first 1.5 s. The
  assistant referee has no box at times.
- `beltinci`: the marker misses the ball mostly in the last 6 s. A blue player is labelled yellow around
  10 s and again for about the last second. Corner flags are drawn as referees. Ball kids and a person
  beyond the touchline are counted as players, in either team.

To see how often the marker is right, one still per second of each video was checked by eye. It counts
as on the ball when a ball is visible right under it.

| Clip | Marker on the ball |
|---|---|
| `dob` | 14 of 18 |
| `ilirija` | 10 of 18 |
| `bravo` | 14 of 18 |
| `beltinci` | 11 of 18 |
| **all** | **49 of 72** |

In the other 23 stills the marker is on a shoe or another object (8), away from any visible ball (14,
some of them with the ball hidden by a player) or not drawn (1).

Six clips were tried and four are shown. The ball path was tuned on `dob`, `ilirija` and `bilje`. An
earlier check of the prototype on the three other clips gave 25 of 32, with `sampion` the weakest at 6 of
11 ([ADR 0006](docs/adr/0006-detection-tracking-split.md)). It counted only stills where the ball can be
seen, so the two figures cannot be compared directly. Both are small samples and not a measured accuracy.

### The pitch model is off by default

The pitch model learned from Bundesliga TV broadcasts, and the demo uses recordings made by a
lower-league club. We ran the model on 19 matches and set a condition for using it: a reliable
homography in at least 60% of the frames of an 18 s window. No window reached it. The best four
reached 52, 47, 43 and 41%.

Even those shares were too kind. With the pitch drawn on the frames, most of the best windows had a
penalty area on open grass. The keypoints agreed with each other but not with the painted lines. A
radar built on this would look convincing and show false positions, so the demo has none
([ADR 0012](docs/adr/0012-pitch-model-off-by-default.md)). To try the model on footage closer to its
training data, set `FUTBOL_EYE_MODELS__PITCH_ENABLED=true`.

## Roadmap

None of this exists yet:

- a radar in the demo, after labelling frames of club footage and training the pitch model again;
- player re-identification and joining the tracks of one player;
- events such as passes;
- a virtual offside line;
- jersey numbers;
- an interactive timeline, with a click to follow one player;
- deployment on Kubernetes.

## Licences and credits

The code and the published weights are licensed under [AGPL-3.0-only](LICENSE), because the models are
built with Ultralytics YOLO26, which is AGPL-3.0
([ADR 0001](docs/adr/0001-agpl-license.md)). If you run a modified version as a network service, you
must offer its source code to the users of that service.

The demo videos are by NK Nafta 1903, licensed
[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). The AGPL does not cover them. The team
assignment follows an approach shown in [roboflow/sports](https://github.com/roboflow/sports).
[CREDITS.md](CREDITS.md) lists every clip, dataset and model, with its source and licence.
