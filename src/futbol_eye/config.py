"""Typed configuration. Every threshold of the pipeline lives here."""

import os
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    PositiveFloat,
    PositiveInt,
    field_validator,
    model_validator,
)
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

from futbol_eye.domain.types import KitColor
from futbol_eye.logging import LogLevel

Channel = Annotated[int, Field(ge=0, le=255)]
BgrColor = tuple[Channel, Channel, Channel]


# User-writable default; the container stack overrides it with /data and /models via env.
_CACHE_ROOT = Path.home() / ".cache" / "futbol-eye"

DetectorSource = Literal["hub", "coco"]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class DetectionConfig(_Frozen):
    imgsz: PositiveInt = Field(default=1280, description="Detector input size in pixels.")
    conf: float = Field(default=0.1, ge=0, le=1, description="Detector confidence threshold.")


class TrackingConfig(_Frozen):
    high_conf_det_threshold: float = Field(
        default=0.6,
        ge=0,
        le=1,
        description="ByteTrack: confidence above which a detection is 'high'.",
    )
    track_activation_threshold: float = Field(
        default=0.7, ge=0, le=1, description="ByteTrack: confidence needed to start a new track."
    )
    lost_track_buffer_s: PositiveFloat = Field(
        default=1.0, description="Seconds a lost track is kept before removal."
    )
    minimum_iou_threshold: float = Field(
        default=0.1, ge=0, le=1, description="ByteTrack: minimum IoU to associate a detection."
    )
    minimum_consecutive_frames: PositiveInt = Field(
        default=2,
        description="Frames a new track must be matched before it gets an id.",
    )
    switch_min_side_s: PositiveFloat = Field(
        default=0.6,
        description=(
            "Shortest side of a track split where its shirt changes, in boxes that show a kit of "
            "the clip, s. Up to 30% of a side may be in another kit (switch_min_side_share), so "
            "a switch seen for about 0.42 s can still split, a few frames off. Tuned on six "
            "broadcast clips."
        ),
    )
    switch_min_side_share: float = Field(
        default=0.7,
        gt=0.5,
        le=1,
        description=(
            "Smallest share of its main kit colour on each side of a split; the other boxes are "
            "misreadings. Tuned on six broadcast clips."
        ),
    )
    switch_referee_kit_min_s: PositiveFloat = Field(
        default=1.0,
        description=(
            "Time's worth of boxes read as referee in one colour from which it is a kit of the "
            "clip, s. Tuned on six broadcast clips."
        ),
    )
    switch_referee_kit_min_share: float = Field(
        default=0.1,
        ge=0,
        le=1,
        description=(
            "Smallest share of the coloured boxes read as referee for their colour to be a kit "
            "of the clip. On six broadcast clips misread colours that are no team's kit reach 9%, "
            "and the rarest real referee shirt has 15%."
        ),
    )


class TeamsConfig(_Frozen):
    n_teams: PositiveInt = Field(default=2, description="Number of KMeans clusters (teams).")
    crops_per_track: PositiveInt = Field(
        default=5,
        description="Crops sampled per track for embedding.",
    )
    seed: int = Field(default=0, description="Random seed for sampling, UMAP and KMeans.")
    torso_inset_fraction: float = Field(
        default=0.2,
        ge=0,
        lt=0.5,
        description="Fraction of the box trimmed on each side to isolate torso.",
    )
    degenerate_embedding_rtol: PositiveFloat = Field(
        default=1e-6,
        description=(
            "Embeddings whose rows all lie within this distance of their mean count as "
            "identical, relative to max(1, norm of the mean) (relative)."
        ),
    )
    kit_crop_inset_fraction: float = Field(
        default=0.25,
        ge=0,
        lt=0.5,
        description=(
            "Fraction of the torso crop trimmed on each side before its shirt colour is read, "
            "to leave out grass and the head."
        ),
    )
    kit_black_max_value: Channel = Field(
        default=60, description="HSV value below which a shirt is black (0-255)."
    )
    kit_grey_max_saturation: Channel = Field(
        default=45,
        description="HSV saturation below which a shirt has no hue: it is white or black (0-255).",
    )
    kit_white_min_value: Channel = Field(
        default=110,
        description="HSV value above which a shirt without a hue is white, not black (0-255).",
    )
    team_kit_min_share: float = Field(
        default=0.5,
        gt=0,
        le=1,
        description=(
            "Smallest share of a player track's boxes with a colour in one team's kit for the "
            "track to belong to that team, whatever the clustering says. The kit must also be "
            "the most common colour of those boxes. Tuned on six broadcast clips."
        ),
    )
    referee_kit_min_share: float = Field(
        default=0.5,
        gt=0,
        le=1,
        description=(
            "Smallest share of a player track's boxes with a colour in one that is neither team's "
            "kit for the track to be taken for a referee. Tuned on six broadcast clips."
        ),
    )
    referee_min_vote_share: float = Field(
        default=0.05,
        gt=0,
        le=1,
        description=(
            "Share of frames read as referee from which a player track in an odd kit is a "
            "referee. On six broadcast clips goalkeepers and players in odd kits stay below it."
        ),
    )
    referee_min_seen_s: PositiveFloat = Field(
        default=1.0,
        description=(
            "Shortest referee track whose kit colour makes a referee of a player track in the "
            "same odd colour, s. Tuned on six broadcast clips: it leaves out brief misreadings."
        ),
    )
    umap_n_components: PositiveInt = Field(default=3, description="UMAP output dimensions.")
    embed_batch_size: PositiveInt = Field(default=32, description="Crops per embedding batch.")


class BallConfig(_Frozen):
    max_gap_s: PositiveFloat = Field(
        default=1.0,
        description=(
            "Longest ball gap interpolated, s. The ball positions on its two sides must also be "
            "at most max_link_s apart."
        ),
    )
    neutral_confidence: float = Field(
        default=0.2,
        ge=0,
        le=1,
        description=(
            "Confidence at which a ball candidate neither helps nor hurts the path it is on "
            "(confidence); each candidate adds the difference times the frame duration. Tuned on "
            "three broadcast clips."
        ),
    )
    free_speed_diag_per_s: NonNegativeFloat = Field(
        default=0.1,
        description=(
            "Ball speed in the image that costs nothing, frame diagonals per second. Tuned on "
            "three broadcast clips."
        ),
    )
    speed_cost: NonNegativeFloat = Field(
        default=0.24,
        description=(
            "Cost of a link between two candidates for each frame diagonal per second above "
            "free_speed_diag_per_s (confidence, times one frame duration). Tuned on three "
            "broadcast clips."
        ),
    )
    skipped_frame_cost: NonNegativeFloat = Field(
        default=0.01,
        description=(
            "Cost of each frame without a ball inside a link "
            "(confidence, times one frame duration). Tuned on three broadcast clips."
        ),
    )
    max_link_speed_diag_per_s: PositiveFloat = Field(
        default=0.75,
        description=(
            "Fastest ball movement within one link, frame diagonals per second. Tuned on three "
            "broadcast clips."
        ),
    )
    max_link_s: PositiveFloat = Field(
        default=1.0,
        description=(
            "Longest time between two linked candidates, s. Tuned on three broadcast clips."
        ),
    )
    restart_cost_s: NonNegativeFloat = Field(
        default=0.12,
        description=(
            "Cost of breaking the path and starting again at another place, "
            "seconds at confidence 1. Tuned on three broadcast clips."
        ),
    )


class PitchConfig(_Frozen):
    length_m: PositiveFloat = Field(default=105.0, description="Pitch length, m (FIFA).")
    width_m: PositiveFloat = Field(default=68.0, description="Pitch width, m (FIFA).")
    keypoint_imgsz: PositiveInt = Field(
        default=640,
        description="Pitch keypoint model input size, px.",
    )
    min_points: PositiveInt = Field(default=4, description="Minimum keypoints for a homography.")
    keypoint_conf: float = Field(
        default=0.5,
        ge=0,
        le=1,
        description="Minimum keypoint confidence.",
    )
    keypoint_box_conf: float = Field(
        default=0.25,
        ge=0,
        le=1,
        description="Minimum pitch pose instance (box) confidence (Ultralytics' predict default).",
    )
    ransac_reproj_threshold_m: PositiveFloat = Field(
        default=1.0, description="RANSAC reprojection threshold in pitch metres."
    )
    max_rms_error_m: PositiveFloat = Field(
        default=2.0, description="Maximum RMS reprojection error to accept a homography, m."
    )
    min_inliers: PositiveInt = Field(
        default=6,
        description=(
            "Minimum RANSAC inliers to accept. 4 is not enough: a homography fits any 4 points "
            "exactly, so there is no redundancy and the error is zero even if they are wrong."
        ),
    )
    min_inlier_ratio: float = Field(
        default=0.6,
        gt=0,
        le=1,
        description=(
            "Smallest share of the confident keypoints that must be RANSAC inliers to accept. "
            "Below it too many keypoints contradict the fit, even if its inliers agree."
        ),
    )
    min_homography_det: PositiveFloat = Field(
        default=1e-12,
        description="Smallest |det| of the Frobenius-normalised homography; below is degenerate.",
    )
    collinearity_tol_m: PositiveFloat = Field(
        default=0.5,
        description=(
            "Pitch points within this distance of a line count as collinear, m. "
            "0.5 m is about the keypoint localisation noise, so sets that are all on one "
            "line except one point are rejected as degenerate."
        ),
    )
    hold_s: PositiveFloat = Field(
        default=0.5, description="Seconds the last good homography is held when detection fails."
    )
    horizon_margin_rel: float = Field(
        default=0.05,
        gt=0,
        lt=1,
        description=(
            "Smallest projective depth w = h31*x + h32*y + h33 allowed for an image point, as a "
            "fraction of w at the bottom-centre pixel (H is sign-normalised so that w > 0 "
            "there). A ground point's distance from the camera grows like 1/w, so 0.05 keeps "
            "every camera-polygon vertex within 20x the bottom-centre distance instead of "
            "hundreds of metres away or mirrored behind the camera when the horizon is in the "
            "frame. The same fraction of the frame's w scale (|h31|*W + |h32|*H + |h33|) is the "
            "smallest usable w at the bottom-centre itself."
        ),
    )
    one_euro_min_cutoff: PositiveFloat = Field(
        default=1.0,
        description="One Euro filter min cutoff, Hz.",
    )
    one_euro_beta: NonNegativeFloat = Field(
        default=0.05,
        description="One Euro filter speed coefficient.",
    )
    one_euro_d_cutoff: PositiveFloat = Field(
        default=1.0, description="One Euro filter derivative cutoff, Hz."
    )
    scene_cut_threshold: float = Field(
        default=0.5,
        ge=0,
        le=1,
        description="Histogram distance above which a scene cut is declared.",
    )

    @model_validator(mode="after")
    def _inliers_cover_points(self) -> Self:
        if self.min_inliers < self.min_points:
            raise ValueError("min_inliers must be >= min_points")
        return self


class MetricsConfig(_Frozen):
    speed_window_s: PositiveFloat = Field(default=1.0, description="Speed smoothing window, s.")
    min_track_age_s: PositiveFloat = Field(
        default=1.0,
        description="Track age before speed is shown, s.",
    )
    max_speed_kmh: PositiveFloat = Field(
        default=38.0,
        description="Fastest plausible player speed, km/h.",
    )
    possession_radius_m: PositiveFloat = Field(
        default=1.5, description="Player-ball distance for possession on a reliable pitch, m."
    )
    possession_radius_box_heights: PositiveFloat = Field(
        default=1.0,
        description="Possession radius in player box heights when no homography, box heights.",
    )
    summary_min_visible_s: PositiveFloat = Field(
        default=3.0, description="Minimum visible time for a track to appear in the summary, s."
    )
    heatmap_bins: tuple[PositiveInt, PositiveInt] = Field(
        default=(52, 34), description="Heatmap resolution (x_bins, y_bins)."
    )
    heatmap_sigma: PositiveFloat = Field(default=1.5, description="Heatmap Gaussian sigma, bins.")


class KitColorsConfig(_Frozen):
    """The colour each named kit is drawn in: close to the shirt and readable on grass."""

    black: BgrColor = Field(
        default=(160, 160, 160),
        description="BGR colour of black kits: light grey, as dark lines are lost on grass.",
    )
    white: BgrColor = Field(default=(245, 245, 245), description="BGR colour of white kits.")
    red: BgrColor = Field(default=(50, 50, 240), description="BGR colour of red kits.")
    orange: BgrColor = Field(default=(0, 140, 255), description="BGR colour of orange kits.")
    yellow: BgrColor = Field(default=(0, 230, 255), description="BGR colour of yellow kits.")
    green: BgrColor = Field(
        default=(140, 255, 0),
        description="BGR colour of green kits: a bright mint, clearly not the pitch.",
    )
    blue: BgrColor = Field(default=(255, 140, 0), description="BGR colour of blue kits.")
    purple: BgrColor = Field(default=(255, 100, 170), description="BGR colour of purple kits.")

    def of(self, kit: KitColor) -> BgrColor:
        """The display colour of `kit`."""
        color: BgrColor = getattr(self, kit.value)
        return color


class RenderConfig(_Frozen):
    kit_colors_bgr: KitColorsConfig = Field(
        default_factory=KitColorsConfig, description="BGR display colour of each named kit colour."
    )
    fallback_team_colors_bgr: tuple[BgrColor, BgrColor] = Field(
        default=((255, 140, 0), (0, 0, 220)),
        description=(
            "BGR colours of team 0 and team 1 when their kits have the same named colour or one "
            "of them is unknown."
        ),
    )
    referee_color_bgr: BgrColor = Field(
        default=(200, 0, 255),
        description="BGR colour of referees: magenta, which no kit colour is drawn in.",
    )
    label_dark_text_bgr: BgrColor = Field(
        default=(20, 20, 20), description="BGR colour of label text on light boxes."
    )
    label_light_text_bgr: BgrColor = Field(
        default=(255, 255, 255), description="BGR colour of label text on dark boxes."
    )
    ball_color_bgr: BgrColor = Field(default=(255, 255, 255), description="BGR colour of the ball.")
    ball_outline_color_bgr: BgrColor = Field(
        default=(20, 20, 20), description="BGR colour of the ball marker outline."
    )
    label_font_scale: PositiveFloat = Field(default=0.5, description="OpenCV label font scale.")
    possession_bar_height_fraction: float = Field(
        default=0.04,
        gt=0,
        le=0.2,
        description="Possession bar height as a fraction of frame height.",
    )


class PipelineConfig(_Frozen):
    detection: DetectionConfig = Field(default_factory=DetectionConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    teams: TeamsConfig = Field(default_factory=TeamsConfig)
    ball: BallConfig = Field(default_factory=BallConfig)
    pitch: PitchConfig = Field(default_factory=PitchConfig)
    metrics: MetricsConfig = Field(default_factory=MetricsConfig)
    render: RenderConfig = Field(default_factory=RenderConfig)
    processing_height: PositiveInt = Field(
        default=720,
        description="Frame height used for processing, px.",
    )

    @model_validator(mode="after")
    def _detector_feeds_low_band(self) -> Self:
        # trackers 2.7.1 treats every detection below high_conf_det_threshold as "low" (no lower
        # bound), so the detector floor must sit strictly under it.
        if self.detection.conf >= self.tracking.high_conf_det_threshold:
            raise ValueError(
                "detection.conf must be < tracking.high_conf_det_threshold, "
                "or ByteTrack never sees low-confidence detections"
            )
        return self


class ModelsConfig(_Frozen):
    detector_repo: str = Field(
        default="FrankImLate/detector",
        description="HF repo of the detector.",
    )
    detector_revision: str | None = Field(
        default="5cb0be02ff10c0b329d35c3b583504312b74b4e4",
        description="Pinned detector commit SHA.",
    )
    detector_file: str = Field(
        default="best.pt",
        description="Detector weights file in the repo (the training notebook publishes best.pt).",
    )
    pitch_enabled: bool = Field(
        default=False,
        description=(
            "Run the pitch keypoint model (experimental, ADR 0012). Without it there is no "
            "radar, heatmap, speed or distance. Needs the hub detector source."
        ),
    )
    pitch_repo: str = Field(
        default="FrankImLate/pitch-keypoints",
        description="HF repo of the pitch model.",
    )
    pitch_revision: str | None = Field(
        default="1ab9640e618770538f27174b41344b211bb2ee50",
        description="Pinned pitch model commit SHA; used only when pitch_enabled.",
    )
    pitch_file: str = Field(default="best.pt", description="Pitch weights file in the repo.")
    siglip_repo: str = Field(
        default="google/siglip-base-patch16-224",
        description="SigLIP HF repo.",
    )
    siglip_revision: str | None = Field(
        default="7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed",
        description="Pinned SigLIP commit SHA (public third-party model, read 2026-12-21).",
    )
    cache_dir: Path = Field(
        default=_CACHE_ROOT / "models", description="Local model cache directory."
    )
    coco_detector_file: str = Field(
        default="yolo26n.pt",
        description=(
            "COCO-pretrained Ultralytics weights used when detector_source is coco; "
            "Ultralytics fetches them by name."
        ),
    )
    detector_source: DetectorSource = Field(
        default="hub",
        description="Where detector weights come from: published hub or COCO fallback.",
    )


class VideoConfig(_Frozen):
    max_timestamp_drift_frames: float = Field(
        default=1.5,
        gt=1,
        le=10,
        description=(
            "Largest distance of a frame from its place at a constant frame rate, in frame "
            "periods. Above 1, so that one dropped frame passes; the rest absorbs timestamps "
            "rounded to the millisecond."
        ),
    )
    ffprobe_timeout_s: float = Field(
        default=30.0,
        gt=0,
        le=300,
        description="Time limit for ffprobe to read the frame timestamps of a clip, s.",
    )


class ApiConfig(_Frozen):
    max_upload_mb: PositiveInt = Field(default=100, description="Largest accepted upload, MiB.")
    max_clip_s: PositiveInt = Field(default=30, description="Longest accepted clip, s.")
    max_input_height: PositiveInt = Field(default=1080, description="Tallest accepted input, px.")
    allowed_media_types: frozenset[str] = Field(
        default=frozenset({"video/mp4", "video/quicktime", "video/webm", "video/x-matroska"}),
        description="Accepted upload media types, without parameters; matched case-insensitively.",
    )

    @field_validator("allowed_media_types")
    @classmethod
    def _lower_case_media_types(cls, value: frozenset[str]) -> frozenset[str]:
        """Media types are case-insensitive; uploads are compared in lower case."""
        return frozenset(media_type.strip().lower() for media_type in value)


class QueueConfig(_Frozen):
    redis_url: str = Field(default="redis://localhost:6379/0", description="Redis connection URL.")
    job_timeout_s: PositiveInt = Field(default=900, description="Hard per-job timeout, s.")
    job_ttl_s: PositiveInt = Field(
        default=86400,
        description="Seconds a job is kept while queued, and again once finished (24 h).",
    )
    queue_name: str = Field(
        default="analysis", min_length=1, description="RQ queue shared by the API and the worker."
    )
    purge_interval_s: PositiveInt = Field(
        default=3600,
        description="Seconds between purges of expired job artifacts in the API process.",
    )
    progress_step: float = Field(
        default=0.01,
        gt=0,
        le=1,
        description="Smallest progress increase written to the job; 1.0 is always written.",
    )


class StorageConfig(_Frozen):
    root: Path = Field(default=_CACHE_ROOT / "data", description="Root directory of job artifacts.")


class Settings(BaseSettings):
    """Top-level settings.

    Precedence, highest first: init arguments, environment variables
    (`FUTBOL_EYE_<GROUP>__<FIELD>`, nested groups joined by `__`), the optional YAML file named
    by `FUTBOL_EYE_CONFIG_FILE`, then the defaults.

    Caveats of pydantic-settings: an environment variable with a misspelled *group* name
    (for example `FUTBOL_EYE_PIPELIN__...`) is silently ignored, while unknown fields inside a
    known group are rejected. Do not mix a whole-group JSON variable with per-field variables for
    the same group.
    """

    model_config = SettingsConfigDict(
        env_prefix="FUTBOL_EYE_", env_nested_delimiter="__", frozen=True
    )

    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    video: VideoConfig = Field(default_factory=VideoConfig)
    api: ApiConfig = Field(default_factory=ApiConfig)
    queue: QueueConfig = Field(default_factory=QueueConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    log_level: LogLevel = Field(default="INFO", description="Log level of the api and worker.")

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        yaml_file = os.environ.get("FUTBOL_EYE_CONFIG_FILE") or None
        if yaml_file is not None and not Path(yaml_file).is_file():
            raise FileNotFoundError(f"FUTBOL_EYE_CONFIG_FILE points to a missing file: {yaml_file}")
        return (
            init_settings,
            env_settings,
            YamlConfigSettingsSource(settings_cls, yaml_file=yaml_file),
        )


@lru_cache(maxsize=1)
def load_settings() -> Settings:
    """Return the process-wide settings, read once from the environment."""
    return Settings()
