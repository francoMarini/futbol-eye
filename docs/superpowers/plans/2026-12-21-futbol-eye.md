# FutbolEye Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or
> superpowers:executing-plans to implement this plan task by task. Steps use checkbox (`- [ ]`)
> syntax for tracking.

**Goal:** Build `futbol-eye`, a typed Python library, CLI, FastAPI + RQ service, training
tooling and Static demo Space that turns short broadcast football clips into an annotated
video, a synchronised radar and an end-of-clip summary. It ships with green CI, published
weights and an honest README.

**Architecture:**
- The deterministic logic (homography, smoothing, ball recovery, metrics, clustering, rendering,
  schemas) is core code with no heavy dependencies and is unit-tested.
- Heavy models (Ultralytics, SigLIP, UMAP, `trackers`) live behind small protocols. Their thin
  adapters are installed only with the `ml` extra.
- One Docker image runs `api` or `worker`. Redis is the queue, and a shared volume stores the
  artifacts.
- A GitHub Actions workflow renders the demo clips on CPU and uploads them to a Static Space.

**Tech Stack:** Python 3.12, uv, ruff, mypy (strict), pytest, hypothesis, pydantic v2,
pydantic-settings, structlog, Typer, FastAPI, RQ, Redis, numpy, OpenCV (headless), scipy,
scikit-learn, supervision; extras: torch (CPU), ultralytics (YOLO26), transformers (SigLIP),
umap-learn, trackers, roboflow, wandb, huggingface_hub; ffmpeg; Docker, docker compose;
GitHub Actions, GHCR; Hugging Face Hub and a Static Space; Playwright (one smoke test).

**Spec:** `docs/superpowers/specs/2026-12-21-futbol-eye-design.md`. Read it before any task.
This plan argues from it and does not repeat its rationale.

## Global Constraints

- Everything in the repository is in English: code, comments, docs, UI, commits, ADRs, model
  cards. Conversation with the owner is in Italian.
- Python version:
  - `.python-version` = `3.12`;
  - `requires-python = ">=3.12,<3.13"`.
- Package and layout:
  - `src/` layout;
  - package `futbol_eye`;
  - display name `FutbolEye`;
  - CLI `futbol-eye`.
- Licence and data wording:
  - The licence is **AGPL-3.0-only** for the code and the published weights.
  - Training data is always called "publicly available", **never "open data"**.
- Zero cost:
  - no paid service;
  - nothing that needs a credit card;
  - no heavy training or inference on the owner's laptop (8 GB RAM, no Docker).
- No secrets in the repo. `ROBOFLOW_API_KEY`, `WANDB_API_KEY` and `HF_TOKEN` come only from env,
  Colab Secrets and GitHub secrets.
- No magic numbers. Every threshold lives in `futbol_eye.config` with the spec's default values:

  | Setting | Default |
  |---|---|
  | `max_clip_s` | 30 |
  | `max_input_height` | 1080 |
  | `processing_height` | 720 |
  | detector imgsz | 1280 (YOLO26s) |
  | keypoint imgsz | 640 (YOLO26n-pose) |
  | keypoint conf | 0.5 |
  | min homography points | 4 |
  | homography hold | 0.5 s |
  | ball max gap | 1.0 s |
  | speed window | 1.0 s |
  | min track age for speed | 1.0 s |
  | max plausible speed | 38 km/h |
  | possession radius | 1.5 m |
  | summary min visible time | 3.0 s |
  | crops per track | 5 |
  | KMeans teams | 2 |
  | job TTL | 24 h |
  | perf target | ≤ 600 s for 20 s at 720p on 4 vCPU |
  | coverage gate | 90 % line + branch |

- Pitch model: FIFA 105 × 68 m, with the 32 keypoints in the order of the Roboflow
  `football-field-detection` dataset.
- Commits and PRs:
  - Commits follow Conventional Commits, small and focused.
  - Each milestone gets its own branch in a git worktree and one PR. `main` is protected and
    merges only with green CI.
- Commits and PR bodies carry no co-author trailer and no tool attribution footer (owner
  decision, 2026-12-21).
- Heavy imports (`torch`, `ultralytics`, `transformers`, `umap`, `trackers`, `roboflow`,
  `wandb`, `huggingface_hub`) appear **only** inside adapter modules listed in
  `[tool.coverage.run] omit`. `import futbol_eye` must work with core deps only.
- Check every third-party API used by an adapter against its official docs at the time of
  implementation: Ultralytics YOLO26, `trackers`, supervision, FastAPI, RQ, the HF Hub and
  Static Spaces. If a signature differs from this plan, keep **our** interface and adapt inside
  the adapter.
- Test markers:
  - default (no marker): core unit tests, run in `ci.yml`;
  - `integration`: needs the `ml` extra, runs inside the Docker image in `e2e.yml`;
  - `e2e`: compose stack;
  - `space`: Playwright.
- **OWNER** marks a task the owner performs. **GATE** marks a stop where the owner must approve
  before work continues.

## Review Focus

1. **Odd video metadata.** A file with fps reported as 0 or NaN, an unreadable frame count, or
   a variable frame rate is rejected with 422 and a clear message, never by a crash. Test:
   Task 29 `test_rejects_zero_fps`.
2. **No players or no ball in the whole clip.** The pipeline completes with empty stats, an
   empty possession table and no ball marker. No `ZeroDivisionError` and no NaN in the
   JSON. Test: Task 26 `test_clip_without_detections_completes`.
3. **Fewer tracks than clusters, or identical kits.** With 0–1 tracks, or all crops identical,
   the team clusterer neither crashes nor raises inside KMeans. Every track gets team `0` and
   the summary still renders. Test: Task 12 `test_fit_with_fewer_tracks_than_teams`.
4. **Portrait or very small input** (e.g. 360 × 640, or 320 × 240). Portrait input is accepted
   and processed at its native size (no upscaling), and the possession bar and labels stay in
   frame. Test: Task 29 `test_portrait_video_is_accepted`, Task 13
   `test_possession_bar_fits_small_frame`.
5. **Worker dies or times out mid-job.** The job ends as `failed` with an error message, its
   partial artifacts are removed, and `GET /v1/jobs/{id}` never reports `running` forever.
   Test: Task 30 `test_job_failure_marks_failed_and_cleans_artifacts`.

---

## Milestone overview

| M | Branch | Tasks | Ends with |
|---|---|---|---|
| 0 | — | 0 | OWNER accounts and repo creation |
| 1 | `m1-scaffolding` | 1–3 | Repo on GitHub, `ci.yml` green |
| 2 | `m2-core` | 4–13 | All deterministic logic, ≥ 90 % coverage |
| 3 | `m3-training` | 14–20 | Notebook ready. OWNER trains, weights on HF Hub |
| 4 | `m4-pipeline` | 21–27 | `futbol-eye analyze` works end to end |
| 5 | `m5-service` | 28–32 | API + worker with full tests |
| 6 | `m6-docker` | 33–36 | Image on GHCR, e2e green with real weights |
| 7 | `m7-demo` | 37–42 | Space online with 4 gated clips |
| 8 | `m8-docs` | 43–45 | README, ADR audit, v1.0.0 |

M3 merges before M4 starts, so the owner can train on Colab while M4–M6 are being built. M4
uses COCO `yolo26n` and fake keypoints until the weights exist.

**Every milestone ends with the same closing task** (listed once here, executed per milestone):
- [ ] Run `make lint typecheck test cov`. Expected: all pass, coverage ≥ 90 %.
- [ ] Invoke `superpowers:requesting-code-review` on the branch. Handle the feedback with
      `superpowers:receiving-code-review`.
- [ ] Push the branch and open a PR with `gh pr create`. The body summarises the tasks and
      links the ADRs.
- [ ] Wait until CI is green, then merge with `superpowers:finishing-a-development-branch`.
      Show the CI output before claiming success (`superpowers:verification-before-completion`).

ADRs live in `docs/adr/NNNN-title.md` (template: Context, Decision, Consequences, Status). Each
ADR is written in the task that makes the decision, as noted per task.

---

## Milestone 0: Owner prerequisites

### Task 0: OWNER, accounts and repo approval

- [ ] **OWNER:** create free accounts on Roboflow, Weights & Biases and Hugging Face. Confirm
      none of them asked for a card.
- [ ] **OWNER:** generate a Roboflow API key, a W&B API key and an HF token (write scope).
      Keep them out of chat.
- [ ] **GATE:** the owner confirms the creation of the public GitHub repo
      `francoMarini/futbol-eye` (used in Task 1, Step 6).

---

## Milestone 1: Scaffolding and CI (`m1-scaffolding`)

### Task 1: Project bootstrap

**Files:**
- Create: `pyproject.toml`, `.python-version`, `.gitignore`, `.pre-commit-config.yaml`,
  `Makefile`, `LICENSE`, `src/futbol_eye/__init__.py`, `src/futbol_eye/py.typed`,
  `tests/unit/test_package.py`, `docs/adr/0000-template.md`, `docs/adr/0001-agpl-license.md`

**Interfaces:**
- Produces:
  - `futbol_eye.__version__: str`;
  - Make targets `setup lint format typecheck test cov`;
  - pytest markers `integration`, `e2e`, `space`.

- [ ] **Step 1: Create the worktree** with `superpowers:using-git-worktrees` (branch
      `m1-scaffolding` from `main`).
- [ ] **Step 2: Write the failing test**

```python
# tests/unit/test_package.py
import futbol_eye

def test_version_is_semver() -> None:
    parts = futbol_eye.__version__.split(".")
    assert len(parts) == 3 and all(p.isdigit() for p in parts)
```

- [ ] **Step 3: Write `pyproject.toml`.**
  - Name `futbol-eye`, version `0.1.0`, licence `AGPL-3.0-only`, hatchling build, dependency
    groups exactly as in spec §6.2, and `[project.scripts] futbol-eye = "futbol_eye.cli:app"`.
  - Torch CPU wheels: `[[tool.uv.index]] name="pytorch-cpu"
    url="https://download.pytorch.org/whl/cpu" explicit=true` with
    `[tool.uv.sources] torch = { index = "pytorch-cpu" }`.
  - Ruff: line-length 100; rules `E,F,W,I,B,UP,N,SIM,RUF,PL,PT` (tune `PLR2004` off for tests
    only).
  - mypy: `strict = true` on `src/futbol_eye`, with `ignore_missing_imports` only for the
    adapter packages.
  - pytest: `addopts = "-m 'not integration and not e2e and not space' --strict-markers"`.
  - Coverage: `branch = true`, `fail_under = 90`, and an `omit` list that starts empty. Adapters
    are appended as they are created, each with a `# reason:` comment.
- [ ] **Step 4: Run the test to make sure it fails.** Run `uv sync` then
      `uv run pytest tests/unit/test_package.py -v`. Expected: FAIL (no `__version__`).
- [ ] **Step 5: Implement.**
  - Set `__version__` via `importlib.metadata.version("futbol-eye")`.
  - Add the `Makefile` targets wrapping `uv run`.
  - Pre-commit: ruff (check + format), mypy, end-of-file and trailing-whitespace hooks, and
    `check-added-large-files --maxkb=2048`.
  - Add the AGPL-3.0 `LICENSE` text and ADR 0001 (AGPL, driven by Ultralytics, applying to the
    weights too).
  - Run `uv run pre-commit install`.
- [ ] **Step 6: Verify.** Run `make lint typecheck test`. Expected: all pass.
- [ ] **Step 7: Commit.** Message `chore: bootstrap project with uv, ruff, mypy and pytest`.
- [ ] **Step 8: Push to GitHub** (after the Task 0 gate).
  - Create the repo and push `main`:
    `gh repo create francoMarini/futbol-eye --public --source . --push`.
  - Then push the `m1-scaffolding` branch.

### Task 2: Typed configuration and structured logging

**Files:**
- Create: `src/futbol_eye/config.py`, `src/futbol_eye/logging.py`,
  `tests/unit/test_config.py`, `tests/unit/test_logging.py`

**Interfaces:**
- Produces:
  - `class Settings(BaseSettings)`: env prefix `FUTBOL_EYE_`, nested delimiter `__`. Fields:
    - `pipeline: PipelineConfig`;
    - `models: ModelsConfig`;
    - `api: ApiConfig`;
    - `queue: QueueConfig`;
    - `storage: StorageConfig`.
  - The config models, all `frozen=True`, with every field holding a spec default from Global
    Constraints:
    - `PipelineConfig`: groups `detection`, `tracking`, `teams`, `ball`, `pitch`, `metrics`,
      `render`;
    - `ModelsConfig`: `detector_repo`, `detector_revision`, `detector_file`, `pitch_repo`,
      `pitch_revision`, `pitch_file`, `siglip_repo`, `siglip_revision`, `cache_dir`, and
      `detector_source: Literal["hub","coco"] = "hub"`;
    - `ApiConfig`: `max_upload_mb`, `max_clip_s=30`, `max_input_height=1080`;
    - `QueueConfig`: `redis_url`, `job_timeout_s`, `job_ttl_s=86400`;
    - `StorageConfig`: `root: Path`.
  - `def load_settings() -> Settings` (cached).
  - `def configure_logging(level: str = "INFO", json: bool = True) -> None`, and
    `def get_logger(name: str) -> structlog.typing.FilteringBoundLogger`.

- [ ] **Step 1: Write failing tests:**
  - `test_defaults_match_spec`, which asserts each default listed in Global Constraints. For
    example:
    - `Settings().pipeline.metrics.max_speed_kmh == 38.0`;
    - `.pitch.hold_s == 0.5`;
    - `.metrics.possession_radius_m == 1.5`;
    - `.metrics.summary_min_visible_s == 3.0`;
    - `.ball.max_gap_s == 1.0`;
    - `.teams.n_teams == 2`;
    - `.teams.crops_per_track == 5`.
  - `test_env_override_nested` (with `FUTBOL_EYE_PIPELINE__METRICS__MAX_SPEED_KMH=40` →
    `40.0`).
  - `test_rejects_non_positive_thresholds` (`ValidationError` for `possession_radius_m=0`).
  - `test_logging_emits_json`: capture stdout, then `json.loads(line)["event"] == "hello"`.
- [ ] **Step 2: Run them to make sure they fail.** Run
      `uv run pytest tests/unit/test_config.py tests/unit/test_logging.py -v`.
- [ ] **Step 3: Implement** the models (with `PositiveFloat`/`PositiveInt` constraints) and the
      structlog JSON setup.
- [ ] **Step 4: Run them to make sure they pass.**
- [ ] **Step 5: Commit.** Message `feat(config): add typed settings and structured logging`.

### Task 3: CI workflow and repository hygiene

**Files:**
- Create: `.github/workflows/ci.yml`, `.github/dependabot.yml`, `.github/CODEOWNERS`,
  `.github/pull_request_template.md`, `.github/ISSUE_TEMPLATE/bug_report.yml`,
  `.github/ISSUE_TEMPLATE/feature_request.yml`, `CONTRIBUTING.md`,
  `docs/adr/0010-coverage-threshold.md`

**Interfaces:**
- Produces: CI jobs named exactly `lint`, `typecheck`, `test`, which the README badges and
  branch protection reference.

- [ ] **Step 1: Write `ci.yml`.**
  - Triggers: `pull_request` and `push` to `main`.
  - Three jobs, each using `astral-sh/setup-uv`, uv cache on, and `uv sync --locked` (core +
    dev):
    - `lint`: `make lint`;
    - `typecheck`: `make typecheck`;
    - `test`: `sudo apt-get install -y ffmpeg`, then `make cov`. It uploads `coverage.xml` as
      an artifact and writes the coverage summary to `$GITHUB_STEP_SUMMARY`.
- [ ] **Step 2: Write `dependabot.yml`.** Weekly updates for the ecosystems `uv`,
      `github-actions` and `docker`. Also add `CODEOWNERS` (`* @francoMarini`), the templates,
      `CONTRIBUTING.md` (setup, make targets, TDD, Conventional Commits, PR flow) and ADR 0010
      (90 % line + branch, adapters omitted and covered by integration/e2e, from spec §11).
- [ ] **Step 3: Verify.** Push the branch and run `gh pr create --fill`, then
      `gh pr checks --watch`. Expected: `lint`, `typecheck` and `test` all succeed.
- [ ] **Step 4: Commit** before pushing. Message
      `ci: add lint, typecheck and test workflow with dependabot`.
- [ ] **Step 5: GATE/OWNER:** approve the branch protection on `main` (require `lint`,
      `typecheck`, `test`; later also `docker`, `e2e`, `space`). I apply it with
      `gh api -X PUT repos/francoMarini/futbol-eye/branches/main/protection` once the owner says
      yes.
- [ ] **Milestone closing task.**

---

## Milestone 2: Deterministic core (`m2-core`)

All tasks in this milestone are core-only, use TDD, and are covered by the 90 % gate.

### Task 4: Domain types

**Files:**
- Create: `src/futbol_eye/domain/__init__.py`, `src/futbol_eye/domain/types.py`,
  `tests/unit/domain/test_types.py`

**Interfaces:**
- Produces:
  - `class Role(StrEnum)`: `BALL="ball"`, `GOALKEEPER="goalkeeper"`, `PLAYER="player"`,
    `REFEREE="referee"`.
  - `class HomographyStatus(StrEnum)`: `RELIABLE`, `HELD`, `LOST`.
  - `FloatArray = NDArray[np.float64]` and `IntArray = NDArray[np.int64]`.
  - `@dataclass(frozen=True) class Detections`:
    - fields `xyxy: FloatArray` (N, 4), `confidence: FloatArray` (N,), `roles: tuple[Role, ...]`;
    - `__len__`, `filter(mask: NDArray[np.bool_]) -> Detections`, `of_roles(*roles: Role) ->
      Detections`, `Detections.empty()`.
  - `@dataclass(frozen=True) class Tracks`: `xyxy`, `confidence`, `roles` and
    `track_ids: IntArray`, with the same helpers.
  - `@dataclass(frozen=True) class VideoInfo`: `fps: float`, `width: int`, `height: int`,
    `n_frames: int`, with the property `duration_s`.
  - `def bottom_center(xyxy: FloatArray) -> FloatArray` (N, 2).

- [ ] **Step 1: Write failing tests:**
  - `test_detections_shape_mismatch_raises` (`ValueError` when `len(roles) != len(xyxy)`);
  - `test_of_roles_filters`;
  - `test_empty_has_zero_len`;
  - `test_bottom_center` (`[[0,0,10,20]]` → `[[5,20]]`);
  - `test_video_info_duration` (fps 25, 500 frames → 20.0).
- [ ] **Step 2: Run them to make sure they fail.** Run
      `uv run pytest tests/unit/domain -v`.
- [ ] **Step 3: Implement**, validating shapes in `__post_init__`.
- [ ] **Step 4: Run them to make sure they pass.**
- [ ] **Step 5: Commit.** Message `feat(domain): add detection, track and video types`.

### Task 5: Pitch model

**Files:**
- Create: `src/futbol_eye/pitch/__init__.py`, `src/futbol_eye/pitch/model.py`,
  `tests/unit/pitch/test_model.py`
- Modify: `CREDITS.md` (create: the MIT attribution for the roboflow/sports keypoint layout)

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class PitchModel`:
    - fields `length_m: float = 105.0` and `width_m: float = 68.0`;
    - `keypoints() -> FloatArray` (32, 2) in metres, origin at the top-left corner, x along
      the length;
    - `flip_index() -> tuple[int, ...]`, the index of each point's mirror under `x → length - x`;
    - `lines() -> list[tuple[FloatArray, FloatArray]]` (segments for drawing);
    - `contains(points: FloatArray, margin_m: float = 0.0) -> NDArray[np.bool_]`.

- [ ] **Step 1: Write failing tests:**
  - `test_has_32_keypoints`;
  - `test_keypoints_inside_pitch` (all within `[0,105] × [0,68]`);
  - `test_flip_index_is_involution` (`flip[flip[i]] == i`);
  - `test_flip_index_mirrors_points` (`kp[flip[i]] ≈ (105 - x_i, y_i)`);
  - `test_penalty_spot_distance`: if the layout includes the penalty-spot-derived points,
    assert the standard 16.5 m box depth and 40.32 m box width from the corner points.
- [ ] **Step 2: Run them to make sure they fail.**
- [ ] **Step 3: Implement.**
  - Copy the **index order** of the 32 vertices from `roboflow/sports`
    `sports/configs/soccer.py` (`SoccerPitchConfiguration.vertices`), which matches the
    dataset.
  - Recompute the coordinates in metres for 105 × 68 using the standard markings: penalty box
    16.5 × 40.32, goal box 5.5 × 18.32, centre circle r = 9.15, penalty spot 11.
  - Compute `flip_index` by nearest mirrored point.
- [ ] **Step 4: Run them to make sure they pass.**
- [ ] **Step 5: Commit.** Message `feat(pitch): add 105x68 pitch model with 32 keypoints`.

### Task 6: Homography fitting

**Files:**
- Create: `src/futbol_eye/pitch/homography.py`, `tests/unit/pitch/test_homography.py`

**Interfaces:**
- Consumes: `PitchModel`, and `PitchConfig` (`min_points=4`, `keypoint_conf=0.5`,
  `ransac_reproj_threshold_m`, `max_rms_error_m`, `min_inliers`).
- Produces:
  - `@dataclass(frozen=True) class HomographyFit`: `matrix: FloatArray` (3×3, image → pitch),
    `rms_error_m: float`, `n_inliers: int`, property `is_reliable(cfg) -> bool`.
  - `def project(matrix: FloatArray, points: FloatArray) -> FloatArray`.
  - `def fit_homography(image_points: FloatArray, confidences: FloatArray, pitch:
    PitchModel, cfg: PitchConfig) -> HomographyFit | None`. It returns `None` when there are
    fewer than `min_points` confident points or they are degenerate.

- [ ] **Step 1: Write failing tests:**
  - `test_recovers_known_homography`: project the pitch keypoints through a known H⁻¹ to get
    image points; the fitted matrix's projection matches within 1e-6 m.
  - `test_returns_none_below_min_points` (3 confident points).
  - `test_ignores_low_confidence_points` (conf 0.4 is dropped).
  - `test_returns_none_for_collinear_points`.
  - `test_ransac_rejects_single_outlier` (one point shifted by 200 px → `n_inliers ==
    n - 1`, rms < 0.1 m).
  - Hypothesis `test_project_round_trip`: for random well-conditioned H and points,
    `project(inv(H), project(H, p)) ≈ p`.
- [ ] **Step 2: Run them to make sure they fail.**
- [ ] **Step 3: Implement** with `cv2.findHomography(..., cv2.RANSAC, threshold)`. The RMS
      error is computed in metres on the inliers. Detect degeneracy with the rank of the
      centred points or with `abs(det(H)) < eps`, taken from the config.
- [ ] **Step 4: Run them to make sure they pass.**
- [ ] **Step 5: Commit.** Message `feat(pitch): fit image-to-pitch homography with quality metrics`.

### Task 7: Homography tracking (quality gate, hold, One Euro, scene cuts)

**Files:**
- Create: `src/futbol_eye/pitch/one_euro.py`, `src/futbol_eye/pitch/scene_cut.py`,
  `src/futbol_eye/pitch/tracker.py`, `tests/unit/pitch/test_one_euro.py`,
  `tests/unit/pitch/test_scene_cut.py`, `tests/unit/pitch/test_tracker.py`,
  `docs/adr/0009-homography-gating-and-smoothing.md`

**Interfaces:**
- Consumes: `HomographyFit`, `project`, `PitchConfig` (`hold_s=0.5`,
  `one_euro_min_cutoff`, `one_euro_beta`, `one_euro_d_cutoff`, `scene_cut_threshold`).
- Produces:
  - `class OneEuroFilter`: `__init__(min_cutoff, beta, d_cutoff)`, `__call__(t: float, x:
    FloatArray) -> FloatArray`, `reset()`.
  - `def is_scene_cut(prev: NDArray[np.uint8], frame: NDArray[np.uint8], threshold: float) ->
    bool` (HSV histogram correlation).
  - `@dataclass(frozen=True) class FrameHomography`: `status: HomographyStatus`,
    `matrix: FloatArray | None`, `camera_polygon_m: FloatArray | None` (4, 2), `rms_error_m:
    float | None`.
  - `class HomographyTracker`: `__init__(cfg: PitchConfig, frame_size: tuple[int, int])`,
    `update(t: float, fit: HomographyFit | None, scene_cut: bool) -> FrameHomography`.

- [ ] **Step 1: Write failing tests:**
  - `test_one_euro_reduces_jitter`: noisy constant input; the output variance is below 25 %
    of the input variance.
  - `test_one_euro_follows_ramp` (lag below a bound after 1 s).
  - `test_scene_cut_identical_frames_false`.
  - `test_scene_cut_black_to_white_true`.
  - `test_reliable_fit_gives_reliable_status` (polygon present, 4 × 2).
  - `test_unreliable_fit_is_held_for_hold_s`: at fps 25, frames 1..12 give `HELD` and
    frame 13 gives `LOST`.
  - `test_lost_has_no_matrix`.
  - `test_scene_cut_resets_hold_and_filter`: after a cut with no fit, the status is `LOST`
    immediately.
  - `test_smoothed_matrix_maps_corners_to_polygon`.
- [ ] **Step 2: Run them to make sure they fail.**
- [ ] **Step 3: Implement.**
  - On a reliable fit, project the 4 image corners, filter them with One Euro, and recompute
    H from the 4 filtered corners with `cv2.getPerspectiveTransform`.
  - On an unreliable fit, keep the last state while `t - t_last_good <= hold_s`.
- [ ] **Step 4: Run them to make sure they pass.** Write ADR 0009.
- [ ] **Step 5: Commit.** Message
      `feat(pitch): gate, hold and smooth homography over time with scene-cut reset`.

### Task 8: Ball recovery

**Files:**
- Create: `src/futbol_eye/ball/__init__.py`, `src/futbol_eye/ball/recovery.py`,
  `tests/unit/ball/test_recovery.py`

**Interfaces:**
- Consumes: `Detections`, and `BallConfig` (`max_gap_s=1.0` and the path costs and limits).
- Produces:
  - `@dataclass(frozen=True) class BallTrack`: `image_xy: FloatArray` (T, 2, NaN where
    missing), `pitch_xy: FloatArray` (T, 2, NaN), `interpolated: NDArray[np.bool_]` (T,).
  - `def ball_candidates(dets: Detections) -> BallCandidates` (centre and confidence of every
    ball box).
  - `def choose_ball_path(frames: Sequence[BallCandidates], fps, frame_diag, cfg, breaks) ->
    BallPath` (at most one candidate per frame: the best-scoring path over each shot, and the
    frames where it starts again elsewhere).
  - `def interpolate_gaps(track: BallTrack, fps: float, cfg: BallConfig) -> BallTrack`.

- [ ] **Step 1: Write failing tests:**
  - `test_smooth_path_beats_more_confident_boxes_elsewhere`;
  - `test_no_link_crosses_a_cut`;
  - `test_short_gap_filled_linearly_and_flagged` (10 missing frames at 25 fps; the midpoint is
    exact and `interpolated` is True only there);
  - `test_gap_longer_than_max_stays_empty` (30 frames);
  - `test_leading_and_trailing_gaps_not_extrapolated`;
  - `test_lone_far_box_is_skipped_and_the_path_goes_on`;
  - hypothesis `test_interpolated_points_lie_between_endpoints`.
- [ ] **Step 2: Run them to make sure they fail.**
- [ ] **Step 3: Implement** with vectorised numpy, never extrapolating.
- [ ] **Step 4: Run them to make sure they pass.**
- [ ] **Step 5: Commit.** Message `feat(ball): choose the ball path and interpolate gaps`.

### Task 9: Kinematics (speed and distance)

**Files:**
- Create: `src/futbol_eye/metrics/__init__.py`, `src/futbol_eye/metrics/kinematics.py`,
  `tests/unit/metrics/test_kinematics.py`

**Interfaces:**
- Consumes: `MetricsConfig` (`speed_window_s=1.0`, `min_track_age_s=1.0`,
  `max_speed_kmh=38.0`).
- Produces:
  - `@dataclass(frozen=True) class TrackSeries`: `frames: IntArray`, `pitch_xy: FloatArray`
    (T, 2, NaN when there is no homography), `reliable: NDArray[np.bool_]`,
    `touches_edge: NDArray[np.bool_]`.
  - `def smooth_positions(xy: FloatArray, fps: float, window_s: float) -> FloatArray`
    (centred moving average, NaN-aware).
  - `def speeds_kmh(series: TrackSeries, fps: float, cfg: MetricsConfig) -> FloatArray`, with
    NaN wherever the speed is hidden.
  - `def distance_m(series: TrackSeries, fps: float, cfg: MetricsConfig) -> float`.

- [ ] **Step 1: Write failing tests:**
  - `test_constant_velocity_speed` (5 m/s for 3 s at 25 fps; shown values within 18.0 ± 0.5
    km/h);
  - `test_speed_hidden_during_first_second`;
  - `test_speed_hidden_when_window_unreliable`;
  - `test_speed_hidden_when_touching_edge`;
  - `test_speed_hidden_above_38_kmh` (12 m/s);
  - `test_distance_straight_line` (10 m → 10 ± 0.2);
  - `test_distance_ignores_unreliable_segments`;
  - hypothesis `test_distance_non_negative_and_monotonic_in_prefix`.
- [ ] **Step 2: Run them to make sure they fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them to make sure they pass.**
- [ ] **Step 5: Commit.** Message
      `feat(metrics): smoothed speed with reliability hiding and distance`.

### Task 10: Possession

**Files:**
- Create: `src/futbol_eye/metrics/possession.py`, `tests/unit/metrics/test_possession.py`

**Interfaces:**
- Consumes: `MetricsConfig` (`possession_radius_m=1.5`, `possession_radius_box_heights`).
- Produces:
  - `@dataclass(frozen=True) class PlayerSnapshot`: `track_id: int`, `team: int`,
    `pitch_xy: FloatArray | None`, `image_xy: FloatArray`, `box_height_px: float`.
  - `class PossessionTracker`: `__init__(cfg)`, `update(ball_pitch: FloatArray | None,
    ball_image: FloatArray | None, players: Sequence[PlayerSnapshot]) -> int | None` (the team
    in possession).
  - `def possession_shares(per_frame: Sequence[int | None]) -> dict[int, float]`.

- [ ] **Step 1: Write failing tests:**
  - `test_nearest_player_within_radius_gets_possession`;
  - `test_no_one_near_keeps_last_team`;
  - `test_no_one_ever_near_is_none`;
  - `test_pixel_fallback_without_homography` (threshold = factor × box height);
  - `test_shares_sum_to_one`;
  - `test_shares_empty_when_no_possession`.
- [ ] **Step 2: Run them to make sure they fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them to make sure they pass.**
- [ ] **Step 5: Commit.** Message
      `feat(metrics): nearest-player possession with sticky last team`.

### Task 11: Heatmaps and clip summary

**Files:**
- Create: `src/futbol_eye/metrics/heatmap.py`, `src/futbol_eye/metrics/summary.py`,
  `tests/unit/metrics/test_heatmap.py`, `tests/unit/metrics/test_summary.py`

**Interfaces:**
- Consumes: `PitchModel`, `TrackSeries`, `speeds_kmh`, `distance_m`, `possession_shares`,
  `MetricsConfig` (`summary_min_visible_s=3.0`, `heatmap_bins`, `heatmap_sigma`).
- Produces:
  - `def team_heatmap(points_m: FloatArray, pitch: PitchModel, cfg: MetricsConfig) ->
    FloatArray` (bins_y, bins_x), normalised to max 1, or all zeros when empty.
  - `@dataclass(frozen=True) class TrackStats`: `track_id`, `team`, `role`, `visible_s`,
    `distance_m: float | None`, `max_speed_kmh: float | None`.
  - `@dataclass(frozen=True) class ClipStats`: `tracks: tuple[TrackStats, ...]` (grouped by
    team, sorted by `visible_s` descending) and `possession: dict[int, float]`.
  - `def build_clip_stats(series: Mapping[int, TrackSeries], teams: Mapping[int, int], roles:
    Mapping[int, Role], possession: Sequence[int | None], fps: float, cfg: MetricsConfig) ->
    ClipStats`.

- [ ] **Step 1: Write failing tests:**
  - `test_heatmap_peak_at_dense_region`;
  - `test_heatmap_empty_is_zeros`;
  - `test_summary_excludes_tracks_under_3s`;
  - `test_summary_sorted_by_team_then_visible_time`;
  - `test_max_speed_none_when_never_shown`;
  - `test_referees_excluded_from_team_rows`.
- [ ] **Step 2: Run them to make sure they fail.**
- [ ] **Step 3: Implement** (`scipy.ndimage.gaussian_filter`).
- [ ] **Step 4: Run them to make sure they pass.**
- [ ] **Step 5: Commit.** Message `feat(metrics): per-team heatmaps and per-track clip summary`.

### Task 12: Team clustering core

**Files:**
- Create: `src/futbol_eye/teams/__init__.py`, `src/futbol_eye/teams/protocols.py`,
  `src/futbol_eye/teams/crops.py`, `src/futbol_eye/teams/clustering.py`,
  `src/futbol_eye/teams/goalkeepers.py`, `src/futbol_eye/teams/pca_reducer.py`,
  `tests/unit/teams/` (one file per module), `docs/adr/0005-team-assignment.md`

**Interfaces:**
- Produces:
  - `class Embedder(Protocol)`: `embed(crops: Sequence[NDArray[np.uint8]]) -> FloatArray`
    (N, D).
  - `class Reducer(Protocol)`: `fit_transform(x: FloatArray) -> FloatArray` and
    `transform(x: FloatArray) -> FloatArray`.
  - `class PcaReducer` (sklearn, `n_components`, `seed`). It is core and serves as the test
    reducer.
  - `def torso_crop(frame: NDArray[np.uint8], xyxy: FloatArray) -> NDArray[np.uint8]`: the
    upper half of the box, inset by a config fraction and clipped to the frame.
  - `def sample_crops_per_track(track_frames: Mapping[int, Sequence[int]], k: int, seed: int)
    -> dict[int, list[int]]`: evenly spaced frames, deterministic.
  - `class TeamClusterer`: `__init__(embedder: Embedder, reducer: Reducer, n_teams: int, seed:
    int)`, `fit_predict_tracks(crops_by_track: Mapping[int, Sequence[NDArray[np.uint8]]]) ->
    dict[int, int]` (per-crop KMeans labels, then a majority vote per track, with ties broken
    by the lowest label).
  - `def assign_goalkeepers(gk_xy: Mapping[int, FloatArray], player_xy: Mapping[int,
    FloatArray], player_team: Mapping[int, int]) -> dict[int, int]` (nearest team centroid).

- [ ] **Step 1: Write failing tests**, with a `FakeEmbedder` that returns the mean RGB of each
      crop:
  - `test_two_kit_colours_form_two_teams`;
  - `test_majority_vote_overrides_minority_crops` (a track with 4 red and 1 blue crops goes to
    the red team);
  - `test_deterministic_with_seed` (two runs give equal dicts);
  - `test_fit_with_fewer_tracks_than_teams` (0 and 1 tracks give `{}` / `{id: 0}` without an
    exception) — **Review Focus 3**;
  - `test_identical_crops_do_not_crash` (all tracks get the same team);
  - `test_goalkeeper_joins_nearest_team`;
  - `test_torso_crop_clipped_to_frame`;
  - `test_sample_crops_evenly_spaced`.
- [ ] **Step 2: Run them to make sure they fail.**
- [ ] **Step 3: Implement.**
  - Guard KMeans: if the number of distinct samples is below `n_teams`, all tracks get team
    `0`.
  - Use `KMeans(n_clusters=n_teams, random_state=seed, n_init="auto")`.
- [ ] **Step 4: Run them to make sure they pass.** Write ADR 0005 (SigLIP + UMAP + KMeans as
      in Roboflow, per-track vote, `Reducer` protocol so the logic is core-tested).
- [ ] **Step 5: Commit.** Message
      `feat(teams): unsupervised team clustering with per-track voting`.

### Task 13: Rendering primitives, H.264 encoding and output schemas

**Files:**
- Create: `src/futbol_eye/render/__init__.py`, `src/futbol_eye/render/palette.py`,
  `src/futbol_eye/render/annotate.py`, `src/futbol_eye/render/encode.py`,
  `src/futbol_eye/render/schemas.py`, `src/futbol_eye/render/heatmap_png.py`,
  `tests/unit/render/` (one file per module)

**Interfaces:**
- Consumes: `Tracks`, `BallTrack`, `PitchModel`, `ClipStats`, and `RenderConfig` (colours,
  label font scale, possession bar height as a fraction of the frame height).
- Produces:
  - `palette.team_colors(kits, cfg) -> TeamColors` (display colours of teams 0 and 1 from their
    kit colours; the Space reads them as hex from `StatsDoc.team_colors`).
  - `def draw_frame(frame: NDArray[np.uint8], tracks: Tracks, teams: Mapping[int, int],
    speeds_kmh: Mapping[int, float], ball_xy: FloatArray, ball_interpolated: bool,
    owner_id: int | None, possession: Mapping[int, float], team_colors: TeamColors,
    cfg: RenderConfig) -> NDArray[np.uint8]`. It uses supervision annotators where they fit and returns a new array.
  - `class H264Writer`: a context manager with `__init__(path: Path, fps: float, size:
    tuple[int, int])` and `write(frame)`. It pipes raw BGR into
    `ffmpeg -c:v libx264 -pix_fmt yuv420p -movflags +faststart`.
  - pydantic models, with `SCHEMA_VERSION = "1"`:
    - `RadarDoc`: `schema_version`, `fps`, `pitch {length_m, width_m}`, `team_colors`, `frames:
      list[RadarFrame]`;
    - `RadarFrame`: `t`, `status`, `camera_polygon | None`, `players: list[RadarPlayer]`,
      `ball: RadarBall | None`;
    - `RadarPlayer`: `id`, `team`, `role`, `x`, `y`;
    - `RadarBall`: `x`, `y`, `interpolated`;
    - `StatsDoc`: `schema_version`, `clip {duration_s, fps, width, height}`,
      `models {detector, pitch, siglip}`, `pipeline_version`, `tracks`, `possession`,
      `team_colors`, `processing_seconds`.
  - `def write_heatmap_png(heatmaps: Mapping[int, FloatArray], pitch: PitchModel, path: Path)
    -> None` (OpenCV only, no matplotlib).

- [ ] **Step 1: Write failing tests:**
  - `test_draw_frame_does_not_mutate_input`;
  - `test_box_drawn_in_team_colour` (sample a pixel on the box edge);
  - `test_hidden_speed_draws_no_label` (with a NaN speed, the region under the box is
    unchanged);
  - `test_possession_bar_proportional` (60/40 split → a pixel-width ratio within 1 px);
  - `test_possession_bar_fits_small_frame` (on 320 × 240 and 360 × 640, the bar stays inside
    the frame) — **Review Focus 4**;
  - `test_h264_writer_produces_h264` (requires ffmpeg: `ffprobe` gives
    `codec_name == "h264"`, `pix_fmt == "yuv420p"`; skip with a reason if ffmpeg is missing
    locally);
  - `test_radar_doc_round_trip` and `test_radar_doc_rejects_nan` (configure pydantic with
    `allow_inf_nan=False`);
  - `test_heatmap_png_written`.
- [ ] **Step 2: Run them to make sure they fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them to make sure they pass.** Then run `make cov`. Expected: ≥ 90 %.
- [ ] **Step 5: Commit.** Message
      `feat(render): frame annotation, H.264 writer, output schemas and heatmap PNG`.
- [ ] **Milestone closing task.**

---

## Milestone 3: Training tooling (`m3-training`)

### Task 14: Dataset specs and download

**Files:**
- Create: `configs/train/detect.yaml`, `configs/train/pitch.yaml`,
  `src/futbol_eye/training/__init__.py`, `src/futbol_eye/training/config.py`,
  `src/futbol_eye/training/datasets.py`, `src/futbol_eye/training/roboflow_adapter.py`
  (omitted from coverage), `tests/unit/training/test_config.py`,
  `tests/unit/training/test_datasets.py`, `docs/adr/0002-training-data-provenance.md`

**Interfaces:**
- Produces:
  - `class DatasetSpec(BaseModel)`: `workspace`, `project`, `version: int`, `format:
    Literal["yolov26", ...]`. Use the format string that Roboflow lists for YOLO26 at
    implementation time.
  - `class TrainConfig(BaseModel)`: `task: Literal["detect","pose"]`, `base_model`,
    `dataset: DatasetSpec`, `imgsz`, `epochs`, `batch`, `patience`, `seed`, `fliplr: float`,
    `wandb_project`, `run_name`, `hf_repo`.
  - `def load_train_config(path: Path) -> TrainConfig`.
  - `def write_pose_data_yaml(dataset_dir: Path, pitch: PitchModel) -> Path`. It writes
    `kpt_shape: [32, 3]` and `flip_idx` from `PitchModel.flip_index()`.
  - Adapter `download_dataset(spec: DatasetSpec, dest: Path, api_key: str) -> Path`.

- [ ] **Step 1: Write failing tests:**
  - `test_detect_config_values` (`imgsz == 1280`, `base_model == "yolo26s.pt"`, task
    `detect`, project `football-players-detection-3zvbc`);
  - `test_pitch_config_values` (`imgsz == 640`, `base_model == "yolo26n-pose.pt"`, project
    `football-field-detection-f07vi`);
  - `test_pose_yaml_has_kpt_shape_and_flip_idx`, which checks that the flip_idx equals
    `PitchModel().flip_index()`. Verify that flip_idx matches the dataset's horizontal-flip
    semantics. If it does not, set `fliplr: 0.0` in `pitch.yaml` and record that decision in
    the YAML comment and in ADR 0002.
- [ ] **Step 2: Run them to make sure they fail.**
- [ ] **Step 3: Implement.** Pin the dataset versions after checking the current versions on
      Universe (v20 / v18 were current on 2026-12-21). Write ADR 0002 ("publicly available"
      wording, DFL "Competition-Use Only", no redistribution, disclosure in the model card).
- [ ] **Step 4: Run them to make sure they pass.**
- [ ] **Step 5: Commit.** Message `feat(training): pinned dataset specs and pose data yaml`.

### Task 15: Resumable training

**Files:**
- Create: `src/futbol_eye/training/resume.py`, `src/futbol_eye/training/train.py` (an
  Ultralytics adapter, omitted from coverage), `tests/unit/training/test_resume.py`

**Interfaces:**
- Produces:
  - `def resolve_resume(run_dir: Path) -> Path | None`: returns `run_dir/weights/last.pt` if it
    exists and the run is not finished. A run is finished when `run_dir/weights/best.pt` and a
    `run_dir/.complete` marker both exist.
  - `def train(cfg: TrainConfig, data_yaml: Path, runs_root: Path) -> Path`, which returns
    `best.pt`. It calls `YOLO(resume_ckpt).train(resume=True)` when resuming, and otherwise
    `YOLO(cfg.base_model).train(data=..., project=runs_root, name=cfg.run_name, imgsz=...,
    epochs=..., seed=..., fliplr=...)`. It enables W&B via `ultralytics.settings`, writes
    `.complete` at the end, and makes `runs_root` point to Google Drive in the notebook.

- [ ] **Step 1: Write failing tests:**
  - `test_resume_none_for_empty_dir`;
  - `test_resume_returns_last_pt`;
  - `test_resume_none_when_complete`.
- [ ] **Step 2: Run them to make sure they fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them to make sure they pass.**
- [ ] **Step 5: Commit.** Message `feat(training): resumable YOLO26 training on Drive`.

### Task 16: Evaluation

**Files:**
- Create: `src/futbol_eye/training/metrics.py`, `src/futbol_eye/training/evaluate.py`
  (adapter, omitted), `tests/unit/training/test_metrics.py`

**Interfaces:**
- Produces:
  - `class DetectionMetrics(BaseModel)`: `map50`, `map50_95`, `per_class: dict[str,
    {map50, map50_95, precision, recall}]`, `ball_recall`.
  - `class PitchMetrics(BaseModel)`: `pose_map50`, `pose_map50_95`,
    `mean_reprojection_error_m`, `frames_with_homography: float`.
  - `def homography_error_on_split(pred_kpts: Sequence[FloatArray], pred_conf:
    Sequence[FloatArray], gt_kpts: Sequence[FloatArray], gt_visible:
    Sequence[NDArray[np.bool_]], pitch: PitchModel, cfg: PitchConfig) -> tuple[float, float]`.
    It returns the mean error in metres of the visible GT keypoints projected with the
    predicted H, and the share of frames where a fit exists.
  - Adapter `evaluate(weights: Path, data_yaml: Path, task) -> DetectionMetrics |
    PitchMetrics`, built from `model.val(split="test")`. It writes `metrics.json`.

- [ ] **Step 1: Write failing tests:**
  - `test_perfect_predictions_zero_error`;
  - `test_known_offset_gives_expected_error`;
  - `test_frames_without_fit_counted`;
  - `test_metrics_json_round_trip`.
- [ ] **Step 2: Run them to make sure they fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them to make sure they pass.**
- [ ] **Step 5: Commit.** Message `feat(training): test-split evaluation incl. homography error`.

### Task 17: Model card and publish

**Files:**
- Create: `src/futbol_eye/training/model_card.py`,
  `src/futbol_eye/training/templates/model_card.md`, `src/futbol_eye/training/publish.py`
  (core, with an injected client), `src/futbol_eye/training/hub_adapter.py` (omitted),
  `tests/unit/training/test_model_card.py`, `tests/unit/training/test_publish.py`

**Interfaces:**
- Produces:
  - `def render_model_card(cfg: TrainConfig, metrics: DetectionMetrics | PitchMetrics,
    wandb_url: str) -> str`. Uses `string.Template`. YAML front matter: `license: agpl-3.0`,
    `library_name: ultralytics`, `tags`, `datasets`.
  - `class HubClient(Protocol)`: `upload_folder(repo_id: str, folder: Path, commit_message:
    str) -> str`, returning the commit SHA.
  - `def publish(folder: Path, repo_id: str, client: HubClient, confirm: Callable[[str],
    bool]) -> str | None`. Returns `None` without uploading when not confirmed.

- [ ] **Step 1: Write failing tests:**
  - `test_card_has_agpl_and_metrics`;
  - `test_card_states_publicly_available_not_open`, which asserts that `"publicly available"`
    is in the card and `"open data"` is not;
  - `test_card_mentions_dfl_provenance`;
  - `test_publish_requires_confirmation` (the fake client is not called);
  - `test_publish_returns_commit_sha`.
- [ ] **Step 2: Run them to make sure they fail.**
- [ ] **Step 3: Implement.** Run the **template prose** through the `humanizer` skill before
      committing. Facts stay unchanged.
- [ ] **Step 4: Run them to make sure they pass.**
- [ ] **Step 5: Commit.** Message `feat(training): model card rendering and confirmed publish`.

### Task 18: CLI for train, evaluate and publish

**Files:**
- Create: `src/futbol_eye/cli.py`, `tests/unit/test_cli.py`

**Interfaces:**
- Consumes: Tasks 14–17.
- Produces: the Typer `app` with these commands:
  - `train {detect|pitch} --config PATH --runs-root PATH`;
  - `evaluate --config PATH --weights PATH --out PATH`;
  - `publish --config PATH --folder PATH [--yes]`.

  Later tasks add `analyze`, `api`, `worker` and `render-demo`. Secrets are read from env
  only, and a missing secret exits with code 2 and a clear message.

- [ ] **Step 1: Write failing tests** with `CliRunner` and monkeypatched adapters:
  - `test_train_dispatches_task`;
  - `test_missing_roboflow_key_exits_2`;
  - `test_publish_without_yes_prompts`;
  - `test_help_lists_commands`.
- [ ] **Step 2: Run them to make sure they fail.**
- [ ] **Step 3: Implement.** Import the adapters lazily inside the command bodies.
- [ ] **Step 4: Run them to make sure they pass.**
- [ ] **Step 5: Commit.** Message `feat(cli): train, evaluate and publish commands`.

### Task 19: Colab notebook and training guide

**Files:**
- Create: `notebooks/train_colab.ipynb`, `docs/training.md`, `tests/unit/test_notebook.py`

**Interfaces:**
- Consumes: the CLI from Task 18. The notebook contains no logic.

- [ ] **Step 1: Write failing tests** that parse the `.ipynb` as JSON:
  - `test_every_code_cell_preceded_by_markdown`;
  - `test_has_three_sections` (markdown headings `## Detection`, `## Pitch keypoints`,
    `## Evaluate & publish`);
  - `test_no_outputs_committed`;
  - `test_no_secret_literals` (regex for `hf_`, a wandb key pattern, `rf_`);
  - `test_secrets_read_via_userdata` (`google.colab.userdata.get` appears).
- [ ] **Step 2: Run them to make sure they fail.**
- [ ] **Step 3: Write the notebook.**
  - Setup cells, each preceded by a detailed markdown cell:
    - check the GPU;
    - mount Drive;
    - clone at tag `TRAIN_TAG`;
    - `pip install ".[ml,train]"`;
    - export the secrets from `userdata`.
  - Then the three sections. Each is runnable alone, re-establishes its own env, and calls
    `futbol-eye train/evaluate/publish` with `--runs-root /content/drive/MyDrive/futbol-eye/runs`.
  - Write `docs/training.md` with step-by-step owner instructions: where to find the secrets
    panel, choosing the T4 runtime, what to do after a disconnect, where to read the HF repo
    and the commit SHA.
  - Run **all markdown cells and `docs/training.md` through `humanizer`**.
- [ ] **Step 4: Run them to make sure they pass.**
- [ ] **Step 5: Commit.** Message `docs(training): colab notebook and step-by-step guide`.
- [ ] **Milestone closing task.** After the merge, tag `train-v1` on `main` and push the tag.

### Task 20: OWNER, train and publish both models

- [ ] **OWNER:** add `ROBOFLOW_API_KEY`, `WANDB_API_KEY` and `HF_TOKEN` to Colab Secrets.
      Create a **public** W&B project named `futbol-eye`.
- [ ] **OWNER:** open the notebook from the GitHub link, choose the T4 runtime, and run
      "Detection". If the session drops, re-run it: it resumes.
- [ ] **OWNER:** run "Pitch keypoints" in a separate session.
- [ ] **OWNER:** run "Evaluate & publish" and confirm both publishes. Send back the two HF repo
      IDs, both commit SHAs and the W&B project URL.
- [ ] **Checkpoint (me):** read both `metrics.json` from the Hub and sanity-check the values
      (mAP within plausible ranges, ball recall reported). Record the repo IDs and SHAs. Task 36 pins them in
      `ModelsConfig`.

---

## Milestone 4: Inference adapters and pipeline (`m4-pipeline`)

### Task 21: Video I/O and detector adapter

**Files:**
- Create: `src/futbol_eye/io/video.py`, `src/futbol_eye/detection/protocols.py`,
  `src/futbol_eye/detection/class_map.py`, `src/futbol_eye/detection/ultralytics_detector.py`
  (omitted), `tests/unit/io/test_video.py`, `tests/unit/detection/test_class_map.py`,
  `tests/integration/test_detector.py`, `tests/fixtures/frames/` (3 JPEG frames, ≤ 200 KB each),
  `tests/conftest.py` (a `synthetic_video` fixture factory using `cv2.VideoWriter` in a tmp
  dir)
- Modify: `CREDITS.md` (fixture frames' source and licence)

**Interfaces:**
- Produces:
  - `def probe(path: Path) -> VideoInfo` (raises `InvalidVideoError` on fps ≤ 0, NaN, or 0
    frames).
  - `def iter_frames(path: Path, target_height: int) -> Iterator[NDArray[np.uint8]]`
    (downscales only, never upscales).
  - `class Detector(Protocol)`: `detect(frame: NDArray[np.uint8]) -> Detections`.
  - `def map_classes(names: Mapping[int, str], source: Literal["hub","coco"]) -> dict[int,
    Role]`. For the hub source, the dataset names map 1:1. For COCO, `person → PLAYER` and
    `sports ball → BALL`, and every other class is dropped.
  - `class UltralyticsDetector(Detector)`: `__init__(weights: Path, imgsz: int, conf: float,
    source)`, calling `model.predict(frame, imgsz=..., conf=..., verbose=False)`.

- [ ] **Step 1: Write failing tests:**
  - `test_probe_synthetic_video`;
  - `test_iter_frames_downscales_to_720`;
  - `test_iter_frames_never_upscales`;
  - `test_probe_rejects_zero_fps` (a fake capture via monkeypatch);
  - `test_coco_mapping_keeps_person_and_ball_only`;
  - integration `test_coco_detector_finds_people_on_fixture_frame` (marker `integration`,
    `yolo26n.pt`).
- [ ] **Step 2: Run the core tests to make sure they fail.**
- [ ] **Step 3: Implement.** Add the adapter to the coverage omit list with a `# reason:`
      comment.
- [ ] **Step 4: Run the core tests to make sure they pass.** Integration tests run in Task 35.
- [ ] **Step 5: Commit.** Message `feat(detection): video io, class mapping and YOLO26 detector adapter`.

### Task 22: Pitch keypoint adapter

**Files:**
- Create: `src/futbol_eye/pitch/protocols.py`,
  `src/futbol_eye/pitch/ultralytics_keypoints.py` (omitted),
  `tests/integration/test_keypoints.py`

**Interfaces:**
- Produces:
  - `class KeypointDetector(Protocol)`: `detect(frame) -> tuple[FloatArray, FloatArray]`,
    returning xy (32, 2) and conf (32,). Missing points have conf 0.
  - `class NullKeypointDetector`: always returns conf 0. It is core, used for degraded mode
    and the pre-weights e2e.
  - `class UltralyticsKeypointDetector`: `__init__(weights, imgsz, conf)`. Takes the
    highest-confidence pitch instance.
- [ ] **Step 1: Write the failing test.** Unit test `test_null_detector_yields_zero_conf`,
      plus an integration test that runs on the fixture frames with the published weights.
      Skip it if `FUTBOL_EYE_MODELS__PITCH_REVISION` is unset.
- [ ] **Step 2: Run it to make sure it fails.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run it to make sure it passes.**
- [ ] **Step 5: Commit.** Message `feat(pitch): keypoint detector protocol and YOLO26-pose adapter`.

### Task 23: Tracker adapter

**Files:**
- Create: `src/futbol_eye/tracking/protocols.py`, `src/futbol_eye/tracking/bytetrack.py`
  (omitted), `tests/integration/test_tracker.py`, `docs/adr/0006-detection-tracking-split.md`,
  `docs/adr/0007-single-detector-1280.md`

**Interfaces:**
- Produces:
  - `class Tracker(Protocol)`: `update(dets: Detections) -> Tracks` and `reset() -> None`.
  - `class ByteTrackAdapter(Tracker)`: `__init__(cfg: TrackingConfig)`. It filters to the
    `PLAYER`, `GOALKEEPER` and `REFEREE` roles, converts to the `trackers` input type and
    keeps the roles per track. Check the `ByteTrackTracker.update()` signature against the
    `trackers` docs and pin the version in `pyproject.toml`.
- [ ] **Step 1: Write failing integration tests:**
  - `test_ids_stable_through_crossing` (two synthetic boxes cross over 50 frames; each keeps
    its ID);
  - `test_ball_never_tracked`;
  - `test_reset_clears_ids`.
- [ ] **Step 2: Run them to make sure they fail** (`uv run pytest -m integration` locally only
      if the owner allows installing `ml`; otherwise this runs in Task 35).
- [ ] **Step 3: Implement.** Write ADRs 0006 and 0007.
- [ ] **Step 4: Verify** in Task 35's integration run.
- [ ] **Step 5: Commit.** Message `feat(tracking): ByteTrack adapter over trackers package`.

### Task 24: SigLIP embedder and UMAP reducer adapters

**Files:**
- Create: `src/futbol_eye/teams/siglip.py` (omitted), `src/futbol_eye/teams/umap_reducer.py`
  (omitted), `tests/integration/test_team_adapters.py`

**Interfaces:**
- Produces:
  - `class SiglipEmbedder(Embedder)`: `__init__(repo: str, revision: str, cache_dir: Path,
    batch_size: int)`. Uses `SiglipVisionModel` + `AutoProcessor`, mean-pooled
    `pooler_output`, `torch.inference_mode()`.
  - `class UmapReducer(Reducer)`: `__init__(n_components: int, seed: int)`.
- [ ] **Step 1: Write failing integration tests:**
  - `test_siglip_embedding_shape` (N crops → (N, 768));
  - `test_umap_reducer_deterministic`;
  - `test_clusterer_with_real_adapters_separates_two_synthetic_kits`.
- [ ] **Step 2: Run them to make sure they fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Verify** in Task 35's integration run.
- [ ] **Step 5: Commit.** Message `feat(teams): SigLIP embedder and UMAP reducer adapters`.

### Task 25: Model weights resolution

**Files:**
- Create: `src/futbol_eye/models/registry.py`, `src/futbol_eye/models/hf_download.py`
  (omitted), `tests/unit/models/test_registry.py`, `docs/adr/0008-weights-from-hub.md`

**Interfaces:**
- Produces:
  - `class Downloader(Protocol)`: `__call__(repo_id: str, filename: str, revision: str,
    cache_dir: Path) -> Path`.
  - `@dataclass(frozen=True) class ResolvedModels`: `detector: Path`, `pitch: Path | None`,
    `detector_source`.
  - `def resolve_models(cfg: ModelsConfig, download: Downloader) -> ResolvedModels`:
    - `detector_source="coco"` → `yolo26n.pt` and `pitch=None`;
    - an unset pitch revision → `pitch=None` (degraded mode).

  Revisions must be 40-hex SHAs.
- [ ] **Step 1: Write failing tests:**
  - `test_hub_source_downloads_pinned_revisions`;
  - `test_coco_source_has_no_pitch_model`;
  - `test_rejects_branch_name_revision` (`"main"` → `ValueError`).
- [ ] **Step 2: Run them to make sure they fail.**
- [ ] **Step 3: Implement.** Write ADR 0008.
- [ ] **Step 4: Run them to make sure they pass.**
- [ ] **Step 5: Commit.** Message `feat(models): resolve pinned weights from Hugging Face Hub`.

### Task 26: Pipeline orchestration

**Files:**
- Create: `src/futbol_eye/pipeline.py`, `src/futbol_eye/components.py`,
  `tests/unit/test_pipeline.py`, `tests/unit/fakes.py` (`FakeDetector`, `FakeTracker`,
  `FakeKeypointDetector`, `FakeEmbedder`, all scripted per frame)

**Interfaces:**
- Consumes: everything in M2, and the protocols from Tasks 21–24.
- Produces:
  - `@dataclass(frozen=True) class PipelineComponents`: `detector`, `tracker`, `keypoints`,
    `embedder`, `reducer`, `pitch: PitchModel`, `model_revisions: dict[str, str]`.
  - `@dataclass(frozen=True) class ClipResult`: `annotated: Path`, `radar: Path`, `stats:
    Path`, `heatmap: Path`, `processing_seconds: float`, `reliable_homography_share: float`.
  - `def analyze_clip(video: Path, out_dir: Path, components: PipelineComponents, cfg:
    PipelineConfig, progress: Callable[[float], None] = lambda _: None) -> ClipResult`:
    - **Pass 1** (progress 0–0.6): per frame, detect, track, find keypoints, fit the
      homography, update the homography tracker and check for scene cuts. Store the per-frame
      state, plus torso crops for the sampled frames only (the sampling frames come from
      `sample_crops_per_track` after the pass, so re-read only the sampled frames).
    - **Team fitting** (0.6–0.7).
    - **Post-processing** (0.7–0.75): ball recovery, series, speeds, possession, stats.
    - **Pass 2** (0.75–1.0): re-read the frames, draw them, `H264Writer`. Then write
      `radar.json`, `stats.json` and `heatmap.png`.
  - `def build_components(settings: Settings) -> PipelineComponents` (in `components.py`,
    which imports the adapters lazily; omitted from coverage).

- [ ] **Step 1: Write failing tests** (a 30-frame synthetic video and fakes):
  - `test_outputs_written_and_valid` (all 4 files exist; `RadarDoc` and `StatsDoc` validate;
    `len(radar.frames) == 30`);
  - `test_progress_monotonic_ends_at_one`;
  - `test_degraded_mode_without_keypoints` (`NullKeypointDetector`: all statuses `LOST`,
    players with no pitch coordinates, speeds hidden, the job completes, and
    `reliable_homography_share == 0.0`);
  - `test_clip_without_detections_completes` — **Review Focus 2**;
  - `test_reliable_share_counts_reliable_frames`;
  - `test_annotated_video_has_same_frame_count`.
- [ ] **Step 2: Run them to make sure they fail.**
- [ ] **Step 3: Implement.** Use memory-light storage: numpy arrays per frame, no full frames
      kept.
- [ ] **Step 4: Run them to make sure they pass.**
- [ ] **Step 5: Commit.** Message `feat(pipeline): two-pass clip analysis producing all artifacts`.

### Task 27: `analyze` CLI command

**Files:**
- Modify: `src/futbol_eye/cli.py`, `tests/unit/test_cli.py`

**Interfaces:**
- Produces: `futbol-eye analyze VIDEO --out DIR`. It prints the artifact paths and the
  processing time, and exits with code 2 on `InvalidVideoError`.
- [ ] **Step 1: Write failing tests:**
  - `test_analyze_invokes_pipeline` (with monkeypatched `build_components` and `analyze_clip`);
  - `test_analyze_invalid_video_exits_2`.
- [ ] **Step 2: Run them to make sure they fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them to make sure they pass.**
- [ ] **Step 5: Commit.** Message `feat(cli): analyze command`.
- [ ] **Milestone closing task.**

---

## Milestone 5: API and worker (`m5-service`)

### Task 28: Artifact store

**Files:**
- Create: `src/futbol_eye/worker/__init__.py`, `src/futbol_eye/worker/store.py`,
  `tests/unit/worker/test_store.py`, `docs/adr/0004-rq-redis-artifact-store.md`

**Interfaces:**
- Produces:
  - `class ArtifactName(StrEnum)`: `ANNOTATED="annotated.mp4"`, `RADAR="radar.json"`,
    `STATS="stats.json"`, `HEATMAP="heatmap.png"`.
  - `class ArtifactStore(Protocol)`:
    - `upload_path(job_id: str) -> Path`;
    - `job_dir(job_id: str) -> Path`;
    - `artifact(job_id: str, name: ArtifactName) -> Path | None`;
    - `delete(job_id: str) -> None`;
    - `purge_older_than(seconds: float, now: float) -> int`.
  - `class LocalArtifactStore(ArtifactStore)`: `__init__(root: Path)`. Job IDs must match
    `^[0-9a-f]{32}$`, otherwise it raises `ValueError`.
- [ ] **Step 1: Write failing tests:**
  - `test_artifact_none_when_missing`;
  - `test_rejects_path_traversal_job_id` (`"../etc"`);
  - `test_delete_removes_job_dir`;
  - `test_purge_older_than`.
- [ ] **Step 2: Run them to make sure they fail.**
- [ ] **Step 3: Implement.** Write ADR 0004.
- [ ] **Step 4: Run them to make sure they pass.**
- [ ] **Step 5: Commit.** Message `feat(worker): local artifact store with id validation and TTL purge`.

### Task 29: Upload validation

**Files:**
- Create: `src/futbol_eye/api/validation.py`, `tests/unit/api/test_validation.py`

**Interfaces:**
- Consumes: `probe`, `ApiConfig`.
- Produces: `def validate_video(path: Path, content_type: str, size_bytes: int, cfg:
  ApiConfig) -> VideoInfo`. It raises one of the following, all subclasses of
  `InputRejected(status: int, title: str, detail: str)`:
  - `UnsupportedMediaType` (415);
  - `PayloadTooLarge` (413);
  - `ClipTooLong` (422);
  - `ResolutionTooHigh` (422);
  - `InvalidVideo` (422).
- [ ] **Step 1: Write failing tests:**
  - `test_accepts_short_720p`;
  - `test_rejects_wrong_mime`;
  - `test_rejects_oversize`;
  - `test_rejects_31_seconds`;
  - `test_rejects_1440p`;
  - `test_rejects_zero_fps` — **Review Focus 1**;
  - `test_portrait_video_is_accepted` (360 × 640) — **Review Focus 4**.
- [ ] **Step 2: Run them to make sure they fail.**
- [ ] **Step 3: Implement.** The height limit applies to `min(width, height)`, so portrait
      input is judged by its short side.
- [ ] **Step 4: Run them to make sure they pass.**
- [ ] **Step 5: Commit.** Message `feat(api): strict upload validation`.

### Task 30: Jobs (RQ)

**Files:**
- Create: `src/futbol_eye/worker/jobs.py`, `tests/unit/worker/test_jobs.py`
- Modify: `pyproject.toml` (dev: `fakeredis`)

**Interfaces:**
- Produces:
  - `class JobStatus(StrEnum)`: `QUEUED`, `RUNNING`, `SUCCEEDED`, `FAILED`, `CANCELLED`.
  - `@dataclass(frozen=True) class JobView`: `id`, `status`, `progress: float`, `error: str |
    None`, `artifacts: tuple[ArtifactName, ...]`.
  - `class JobService`:
    - `__init__(queue: rq.Queue, store: ArtifactStore, cfg: QueueConfig)`;
    - `submit(job_id: str) -> None`, which enqueues `futbol_eye.worker.jobs.run_analysis` with
      `job_timeout`, `result_ttl=job_ttl_s`, `failure_ttl=job_ttl_s`;
    - `get(job_id) -> JobView | None`;
    - `cancel_or_delete(job_id) -> bool`.
  - `def run_analysis(job_id: str) -> None`. It loads settings, builds the components once per
    worker process (module-level cache), calls `analyze_clip` with a progress callback that
    writes `job.meta["progress"]`, and on any exception deletes the partial artifacts and
    re-raises.
- [ ] **Step 1: Write failing tests** (fakeredis, `Queue(is_async=False)`, fake pipeline via
      monkeypatch):
  - `test_submit_then_succeeded_with_artifacts`;
  - `test_progress_recorded`;
  - `test_unknown_job_is_none`;
  - `test_cancel_queued_job` (async queue, not started);
  - `test_job_failure_marks_failed_and_cleans_artifacts` — **Review Focus 5**;
  - `test_status_mapping_from_rq` (`started → RUNNING`, `stopped`/`canceled → CANCELLED`).
- [ ] **Step 2: Run them to make sure they fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them to make sure they pass.**
- [ ] **Step 5: Commit.** Message `feat(worker): RQ job service with progress and failure cleanup`.

### Task 31: FastAPI app

**Files:**
- Create: `src/futbol_eye/api/__init__.py`, `src/futbol_eye/api/app.py`,
  `src/futbol_eye/api/schemas.py`, `src/futbol_eye/api/errors.py`,
  `tests/api/test_jobs_api.py`, `tests/api/test_health.py`,
  `docs/adr/0011-unauthenticated-api.md`

**Interfaces:**
- Consumes: `JobService`, `ArtifactStore`, `validate_video`, `Settings`.
- Produces:
  - `def create_app(settings: Settings, jobs: JobService, store: ArtifactStore, redis_ping:
    Callable[[], bool]) -> FastAPI`, with the routes from spec §8.1.
  - The `POST` response is `202 {"job_id": str, "status_url": str}`.
  - Errors use `application/problem+json` with `type`, `title`, `status`, `detail`.
  - Uploads stream to disk in chunks, aborting with 413 past the size limit.
- [ ] **Step 1: Write failing tests** (`TestClient`, fakeredis, sync queue, fake pipeline):
  - `test_post_returns_202_and_status_url`;
  - `test_full_lifecycle_to_succeeded`;
  - `test_get_unknown_job_404_problem_json`;
  - `test_post_wrong_mime_415`;
  - `test_post_too_large_413`;
  - `test_post_too_long_422`;
  - `test_artifact_download_200_and_content_type`;
  - `test_artifact_unknown_name_404`;
  - `test_artifact_before_done_404`;
  - `test_delete_queued_cancels`;
  - `test_delete_finished_removes_artifacts`;
  - `test_healthz_200`;
  - `test_readyz_503_when_redis_down`;
  - `test_openapi_lists_v1_routes`.
- [ ] **Step 2: Run them to make sure they fail.**
- [ ] **Step 3: Implement.** Write ADR 0011.
- [ ] **Step 4: Run them to make sure they pass.**
- [ ] **Step 5: Commit.** Message `feat(api): v1 jobs API with problem+json errors`.

### Task 32: `api` and `worker` entrypoints

**Files:**
- Modify: `src/futbol_eye/cli.py`, `tests/unit/test_cli.py`
- Create: `src/futbol_eye/api/main.py` (the app factory reading settings, omitted only if it
  is pure wiring)

**Interfaces:**
- Produces:
  - `futbol-eye api --host --port` (uvicorn);
  - `futbol-eye worker`: an RQ `Worker` on queue `analysis`. On start it calls
    `store.purge_older_than(job_ttl_s)` and preloads the models.
- [ ] **Step 1: Write failing tests:**
  - `test_api_command_calls_uvicorn`;
  - `test_worker_command_purges_and_starts` (monkeypatched).
- [ ] **Step 2: Run them to make sure they fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them to make sure they pass.**
- [ ] **Step 5: Commit.** Message `feat(cli): api and worker entrypoints`.
- [ ] **Milestone closing task.**

---

## Milestone 6: Docker, compose and e2e (`m6-docker`)

### Task 33: Image and compose

**Files:**
- Create: `docker/Dockerfile`, `.dockerignore`, `docker-compose.yml`, `docker/README.md`
  (only if the README section later needs it; otherwise skip)

**Interfaces:**
- Produces:
  - The image `ghcr.io/francomarini/futbol-eye`.
  - Compose services:
    - `redis` (`redis:7-alpine`);
    - `api` (command `futbol-eye api`, port 8000);
    - `worker` (command `futbol-eye worker`).
  - Volumes `artifacts` (mounted at `/data`) and `models` (mounted at `/models`, the HF cache).
  - `FUTBOL_EYE_*` env from `.env.example`.
- [ ] **Step 1: Write the Dockerfile.**
  - A `builder` stage (python:3.12-slim + uv) runs `uv sync --locked --no-dev --extra ml` into
    `/opt/venv`, with torch from the CPU index.
  - A `runtime` stage (python:3.12-slim) adds ffmpeg, copies the venv and the source, and
    runs as a non-root user `app` (uid 1000).
  - `HEALTHCHECK` for the API.
- [ ] **Step 2: Write `docker-compose.yml`.** Redis gets a healthcheck, and `api` and `worker`
      use `depends_on: condition: service_healthy`. Compose is scalable with
      `--scale worker=N` (no `container_name`, no fixed worker ports). Add `.env.example`.
- [ ] **Step 3: Verify in CI** (Task 34): the image builds, and `docker run --rm IMAGE
      futbol-eye --help` exits 0.
- [ ] **Step 4: Commit.** Message `build(docker): multi-stage CPU image and compose stack`.

### Task 34: Docker and release workflows

**Files:**
- Create: `.github/workflows/docker.yml`, `.github/workflows/release.yml`

- [ ] **Step 1: Write `docker.yml`** (job name `docker`):
  - triggers: PR, push to main;
  - free disk with `jlumbroso/free-disk-space` or an explicit `rm -rf` of the toolcaches;
  - buildx with the GHA cache;
  - the `--help` smoke test;
  - on `main`, push `:edge` and `:sha-<short>` to GHCR (`permissions: packages: write`);
  - log the image size to the step summary.
- [ ] **Step 2: Write `release.yml`.** On tags `v*.*.*`, build and push `:vX.Y.Z` and
      `:latest`.
- [ ] **Step 3: Verify.** Push the branch and run `gh pr checks --watch`. Expected: `docker`
      succeeds and the image size is in the summary.
- [ ] **Step 4: Commit.** Message `ci: build image and publish to GHCR`.

### Task 35: Integration and e2e tests in CI

**Files:**
- Create: `tests/e2e/test_compose_stack.py`, `tests/fixtures/e2e_clip.mp4` (a 3 s, 720p clip
  from a Nafta CC BY 3.0 source, ≤ 1.5 MB), `.github/workflows/e2e.yml`
- Modify: `CREDITS.md` (fixture clip attribution)

**Interfaces:**
- Consumes: the image, compose and the API contract.
- Produces: the CI job `e2e`.
- [ ] **Step 1: GATE.** Ask the owner to confirm downloading the Nafta source file to cut the
      fixture (name the file, the source and the size). Cut it with
      `ffmpeg -ss <t> -t 3 -vf scale=-2:720 -an -c:v libx264`, in CI or Colab if the file is
      too large for the laptop.
- [ ] **Step 2: Write the failing e2e test** (marker `e2e`):
  - `test_submit_clip_and_get_artifacts`, which POSTs the fixture, polls `status_url` every
    5 s for up to 600 s, asserts `succeeded`, downloads the 4 artifacts, validates `RadarDoc`
    and `StatsDoc`, and checks that `annotated.mp4` is H.264 via ffprobe;
  - `test_scaled_workers_process_concurrently` (submit 2 jobs with `--scale worker=2`; both
    succeed).
- [ ] **Step 3: Write `e2e.yml`** (job name `e2e`):
  - Free disk, build the image (GHA cache), then `actions/cache` for the `models` volume
    directory.
  - Run `docker compose run --rm worker pytest -m integration tests/integration`, then
    `docker compose up -d --scale worker=2` and `uv run pytest -m e2e`.
  - On failure, dump `docker compose logs`.
  - Env: `FUTBOL_EYE_MODELS__DETECTOR_SOURCE=coco` until Task 20 is done; afterwards use the
    pinned hub revisions.
- [ ] **Step 4: Verify** with `gh pr checks --watch`. Expected: `e2e` succeeds, and the
      integration tests from Tasks 21–24 pass.
- [ ] **Step 5: Commit.** Message `test(e2e): compose stack end-to-end with integration tests in image`.

### Task 36: Checkpoint, real weights in e2e

- [ ] Once Task 20 is done, set the published repo IDs and SHAs as the `ModelsConfig`
      defaults, and switch `e2e.yml` to `detector_source=hub`.
- [ ] Verify that all jobs are green: `lint`, `typecheck`, `test`, `docker`, `e2e`. Extend
      branch protection to require `docker` and `e2e` (**OWNER** approves).
- [ ] Commit. Message `chore: pin published model revisions`.
- [ ] **Milestone closing task.**

---

## Milestone 7: Demo (`m7-demo`)

> **Amended on 2026-12-22 (owner decision, ADR 0012).** The pitch model failed the go/no-go check on
> 19 matches, so it is off by default and the demo has no radar. The tasks below replace the original
> ones.

### Task 36c: Pitch model off by default

**Files:**
- Modify: `src/futbol_eye/config.py`, `src/futbol_eye/models/registry.py`,
  `src/futbol_eye/components.py`, `src/futbol_eye/pipeline/{run,types,outputs}.py`,
  `src/futbol_eye/cli.py`, the tests, `.env.example`, ADR 0008

**Interfaces:**
- Produces:
  - `ModelsConfig.pitch_enabled: bool = False`;
  - `ResolvedModels.pitch` is `None` when it is off, and nothing is downloaded for it;
  - `ClipResult.radar: Path | None`, `ClipResult.heatmap: Path | None` and
    `ClipResult.reliable_homography_share: float | None`, all `None` when it is off;
  - `PipelineConfig.demo_min_reliable_share` is removed.
- [ ] **Step 1: Write failing tests:**
  - `test_pitch_model_is_off_by_default`;
  - `test_disabled_pitch_is_not_downloaded`;
  - `test_analysis_without_pitch_writes_no_radar_or_heatmap`;
  - `test_analysis_with_pitch_writes_all_artifacts`;
  - `test_annotated_video_has_no_speed_label_without_pitch`;
  - an API test: a finished job without the pitch model lists exactly `annotated.mp4` and
    `stats.json`, and asking for `radar.json` gives 404.
- [ ] **Step 2: Implement**, then adapt the e2e test to the two artifacts.
- [ ] **Step 3: Commit.** Message `feat(pipeline): make the pitch model optional and off by default`.

### Task 37: Clip catalogue

**Files:**
- Create: `demo/clips.yaml`, `src/futbol_eye/demo/catalog.py`,
  `tests/unit/demo/test_catalog.py`
- Modify: `CREDITS.md`

**Interfaces:**
- Produces:
  - `class DemoClip(BaseModel)`: `slug`, `title`, `source_url`, `sha256` (of the segment file),
    `start_s: float`, `duration_s: float` (15–20), `license: Literal["CC-BY-3.0"]`,
    `attribution: str`, `license_url`.
  - `def load_catalog(path: Path) -> list[DemoClip]`.
- [ ] **Step 1: Write failing tests:**
  - `test_catalog_has_four_clips_from_distinct_matches`;
  - `test_durations_between_15_and_20`;
  - `test_licenses_allowed_only`;
  - `test_slugs_are_unique`.
- [ ] **Step 2: Propose segments:** 4 primaries and 2 alternates from first-team matches, with
      open play, a steady wide camera and kits that are easy to tell apart.
- [ ] **Step 3: GATE/OWNER:** approve the segment list. Re-verify that the Commons licence review
      status and the YouTube CC flag are unchanged.
- [ ] **Step 4: Implement**, then run the tests to make sure they pass.
- [ ] **Step 5: Commit.** Message `feat(demo): licensed demo clip catalogue`.

### Task 38: `render-demo` command

**Files:**
- Create: `src/futbol_eye/demo/render.py`, `src/futbol_eye/demo/manifest.py`,
  `tests/unit/demo/test_render.py`
- Modify: `src/futbol_eye/cli.py`

**Interfaces:**
- Consumes: `analyze_clip`, `DemoClip`.
- Produces:
  - `class ManifestClip(BaseModel)`: `slug`, `title`, `source_url`, `attribution`, `license_url`,
    `video`, `stats`, `processing_seconds`.
  - `class Manifest(BaseModel)`: `clips: list[ManifestClip]`, `generated_at`, `models`.
  - CLI `futbol-eye render-demo --catalog demo/clips.yaml --out build/space --sources DIR`. It
    checks every `DIR/<slug>.mp4` against its `sha256` before any model loads, analyses each clip,
    writes `manifest.json`, and produces `demo.gif` (ffmpeg palettegen, 480 px wide, ~8 s, from the
    first clip).
- [ ] **Step 1: Write failing tests:**
  - `test_render_writes_manifest_and_assets`;
  - `test_render_names_every_clip_that_is_missing_or_different`;
  - `test_manifest_round_trip`.
- [ ] **Step 2: Implement**, then run the tests to make sure they pass.
- [ ] **Step 3: Commit.** Message `feat(demo): render-demo command`.

### Task 39: GATE, Space mockup

**Files:**
- Create: `space/mockup/index.html` (throwaway, deleted in Task 40)

- [ ] **Step 1:** Read the `design` guidance (artifacts `guide` topic `design`), then build a
      static mockup with fake data:
  - the dark broadcast-graphics style;
  - the clip selector with attributions;
  - the video as the main element;
  - possession, and the per-track table (grouped by team, visible time);
  - the note on how possession is estimated;
  - the responsive stacked layout.
- [ ] **Step 2: GATE/OWNER:** show the mockup and iterate until the owner approves.

### Task 40: Static Space implementation

**Files:**
- Create: `space/index.html`, `space/styles.css`, `space/js/app.js`, `space/js/stats.js`,
  `space/README.md` (HF Space card: `sdk: static`, title, licence),
  `tests/space/test_space_smoke.py`, `tests/space/fixtures/` (a tiny manifest, a 2 s video,
  stats.json), `docs/adr/0003-static-space.md`
- Modify: `.github/workflows/ci.yml` (add the job `space`)
- Delete: `space/mockup/`

**Interfaces:**
- Consumes: the `manifest.json` and `StatsDoc` schemas.
- [ ] **Step 1: Write the failing smoke test** (marker `space`, Python Playwright, served with
      `http.server` from a tmp copy of `space/` plus the fixtures):
  - `test_page_lists_clips_with_attribution`;
  - `test_stats_match_the_fixture`;
  - `test_switching_clip_updates_video_and_stats`;
  - `test_no_console_errors`.
- [ ] **Step 2: Implement** per the approved mockup. Run the Space card description through
      `humanizer`. ADR 0003: the free tier only allows Static, and a single container never runs
      the stack.
- [ ] **Step 3:** Add the `space` job to `ci.yml` (`uv run playwright install --with-deps
      chromium`, then `uv run pytest -m space`).
- [ ] **Step 4: Commit.** Message `feat(space): static demo page`.

### Task 41: `render-demo` workflow

**Files:**
- Create: `.github/workflows/render-demo.yml`

- [ ] **Step 1: OWNER:** create the Static Space on Hugging Face (`sdk: static`), or approve
      creating it with the owner's token. Add `HF_TOKEN` to the GitHub repo secrets.
- [ ] **Step 2: Write the workflow.**
  - Trigger: `workflow_dispatch` with the optional input `publish_run`, the id of an earlier render
    run. Empty means render. What is published is then exactly what the owner looked at.
  - Without `publish_run`, the job `render`:
    - free disk;
    - pull `ghcr.io/francomarini/futbol-eye:sha-<short>` of the commit it runs on, so that the image,
      the catalogue and the page match;
    - download the four segments from the pre-release `demo-clips-v1` of this repository with
      `gh release download`;
    - run `futbol-eye render-demo` inside the container, and write the time per clip to the step
      summary;
    - upload the site, `space/` plus the rendered assets, as the artifact `demo-site`, and
      `demo.gif` as `demo-gif` (for Task 43). Both are kept for 14 days.
  - With `publish_run`, the job `publish`: check that the run is a successful render on `main` and
    that its site is complete, then run `huggingface_hub upload_folder` to the Space.
- [ ] **Step 3: Commit.** Message `ci: render-demo workflow publishing to the static space`.
- [ ] **Milestone closing task** (the workflow runs only after merge, in Task 42).

### Task 42: Render and publish the demo

The first two steps come now. The others come after Task 43 is merged, because the page sends the
reader to the list of known errors in the README.

- [ ] When the Docker workflow has pushed the image of the commit, run
      `gh workflow run render-demo.yml`. Read the processing time per clip (target ≤ 600 s).
- [ ] **GATE/OWNER:** look at every rendered clip (teams, tracks, ball) and swap in an alternate
      where one is poor. A new segment goes in a new clips release, with its `sha256` in
      `demo/clips.yaml`.
- [ ] **After Task 43:** check the Commons licence review of `dob` and `beltinci` again, and that
      their YouTube pages still show the CC licence, as `CREDITS.md` asks. Update `CREDITS.md`: the
      review status, and that the analysis overlay is drawn on top.
- [ ] Publish with `gh workflow run render-demo.yml -f publish_run=<id of the render run>`. Render
      again first if the artifact has expired (14 days) or if the clips or the page have changed.
- [ ] Verify that the Space loads, plays all 4 clips and shows the attributions. Take a screenshot.

---

## Milestone 8: Documentation and release (`m8-docs`)

### Task 43: README

**Files:**
- Create: `README.md`, `docs/assets/demo.gif` (from the `render-demo` artifact, ≤ 5 MB),
  `docs/assets/architecture.md` (only if Mermaid is too long for the README; otherwise skip)
- Modify: `CREDITS.md` (final)

- [ ] **Step 1:** Invoke the `create-readme` skill. The required sections are:
  - a one-line pitch;
  - the demo GIF and the Space link;
  - CI badges (`lint`, `typecheck`, `test`, `docker`, `e2e`, `space`);
  - what it does;
  - the Mermaid architecture, including the "Space is static, the stack runs in compose"
    note;
  - a docker compose quickstart with `--scale worker=3`;
  - API usage with `curl`;
  - training and evaluation, with the **real metrics** from both `metrics.json`, the W&B link
    and "publicly available" data provenance;
  - the measured processing time;
  - the project structure;
  - tests (markers and how coverage is gated);
  - limitations, which must cover:
    - the known errors of the demo, clip by clip (the Space page refers to this list);
    - a single camera, so off-screen players are unseen and distances cover visible time
      only;
    - domain shift, and why the pitch model is off by default (ADR 0012);
    - possession estimated from image distances, with no ground truth;
    - one row per track, not per player;
    - the unauthenticated API;
  - roadmap (radar with labelled club footage, events, offside line, jersey numbers, interactive timeline/click, re-ID and
    track stitching, Kubernetes);
  - data and model licences and credits;
  - the AGPL-3.0 licence.
- [ ] **Step 2:** Run `humanizer` on the README, on both model cards (re-upload the cards via
      `futbol-eye publish --card-only`; add that flag with a test in this task:
      `test_publish_card_only_uploads_readme_only`), and on the Space description. Facts stay
      unchanged.
- [ ] **Step 3: Verify.** Every number in the README equals its source (`metrics.json`, the
      render-demo summary). No sentence says "open data". All links resolve (`lychee` or a
      manual check).
- [ ] **Step 4: Commit.** Message `docs: write README with real metrics and honest limitations`.

### Task 44: ADR audit

- [ ] Check that ADRs 0001–0012 exist, are numbered and are linked from the README
      ("Design decisions"). Add `docs/adr/README.md` as an index.
- [ ] Commit. Message `docs(adr): index architecture decision records`.
- [ ] **Milestone closing task.**

### Task 45: Definition of done and release

- [ ] Using `superpowers:verification-before-completion`, show evidence for each item:
  - all CI jobs are green on `main` (`gh run list --branch main`);
  - both models are on HF Hub with model cards and real metrics (links);
  - the Space is online with 4 licensed clips (screenshot);
  - the README is complete, humanized and honest;
  - the ADRs are present;
  - no paid service or card is required anywhere.
- [ ] Tag `v1.0.0` (with **OWNER** approval) and push it. `release.yml` publishes
      `:v1.0.0`. Verify that the package is visible on GHCR.
