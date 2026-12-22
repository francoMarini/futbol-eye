import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from futbol_eye.config import (
    DetectionConfig,
    MetricsConfig,
    PipelineConfig,
    PitchConfig,
    RenderConfig,
    Settings,
    TrackingConfig,
    load_settings,
)


def test_defaults_match_spec() -> None:
    s = Settings()
    p = s.pipeline
    assert p.detection.imgsz == 1280
    assert p.pitch.keypoint_imgsz == 640
    assert p.processing_height == 720
    assert p.pitch.keypoint_conf == 0.5
    assert p.pitch.keypoint_box_conf == 0.25
    assert p.pitch.min_points == 4
    assert p.pitch.min_inliers == 6
    assert p.pitch.min_inlier_ratio == 0.6
    assert p.pitch.hold_s == 0.5
    assert p.pitch.min_homography_det == 1e-12
    assert p.pitch.collinearity_tol_m == 0.5
    assert p.pitch.length_m == 105.0
    assert p.pitch.width_m == 68.0
    assert p.ball.max_gap_s == 1.0
    assert p.metrics.speed_window_s == 1.0
    assert p.metrics.min_track_age_s == 1.0
    assert p.metrics.max_speed_kmh == 38.0
    assert p.metrics.possession_radius_m == 1.5
    assert p.metrics.summary_min_visible_s == 3.0
    assert p.teams.crops_per_track == 5
    assert p.teams.n_teams == 2
    assert p.teams.kit_crop_inset_fraction == 0.25
    assert p.teams.kit_black_max_value == 60
    assert p.teams.kit_grey_max_saturation == 45
    assert p.teams.kit_white_min_value == 110
    assert p.teams.team_kit_min_share == 0.5
    assert p.teams.referee_kit_min_share == 0.5
    assert p.teams.referee_min_vote_share == 0.05
    assert p.teams.referee_min_seen_s == 1.0
    assert p.tracking.switch_min_side_s == 0.6
    assert p.tracking.switch_min_side_share == 0.7
    assert p.tracking.switch_referee_kit_min_s == 1.0
    assert p.tracking.switch_referee_kit_min_share == 0.1
    assert p.teams.degenerate_embedding_rtol == 1e-6
    assert s.queue.job_ttl_s == 86400
    assert s.api.max_clip_s == 30
    assert s.api.max_input_height == 1080
    assert s.models.detector_source == "hub"
    assert s.storage.root == Path.home() / ".cache" / "futbol-eye" / "data"
    assert s.models.cache_dir == Path.home() / ".cache" / "futbol-eye" / "models"
    assert p.ball.neutral_confidence == 0.2
    assert p.ball.free_speed_diag_per_s == 0.1
    assert p.ball.speed_cost == 0.24
    assert p.ball.skipped_frame_cost == 0.01
    assert p.ball.max_link_speed_diag_per_s == 0.75
    assert p.ball.max_link_s == 1.0
    assert p.ball.restart_cost_s == 0.12
    assert p.detection.conf == 0.1


@pytest.mark.parametrize(
    ("model", "repo", "revision"),
    [
        ("detector", "FrankImLate/detector", "5cb0be02ff10c0b329d35c3b583504312b74b4e4"),
        ("pitch", "FrankImLate/pitch-keypoints", "1ab9640e618770538f27174b41344b211bb2ee50"),
    ],
)
def test_defaults_are_the_published_revisions(model: str, repo: str, revision: str) -> None:
    models = Settings().models
    pinned = getattr(models, f"{model}_revision")
    assert getattr(models, f"{model}_repo") == repo
    assert pinned == revision
    assert re.fullmatch(r"[0-9a-f]{40}", pinned)


def test_pitch_model_is_off_by_default() -> None:
    assert Settings().models.pitch_enabled is False


def test_env_override_nested(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FUTBOL_EYE_PIPELINE__METRICS__MAX_SPEED_KMH", "40")
    assert Settings().pipeline.metrics.max_speed_kmh == 40.0


def test_rejects_non_positive_thresholds() -> None:
    with pytest.raises(ValidationError):
        MetricsConfig(possession_radius_m=0)


def test_models_are_frozen() -> None:
    with pytest.raises(ValidationError):
        Settings().pipeline.metrics.max_speed_kmh = 1.0  # type: ignore[misc]


def test_load_settings_is_cached() -> None:
    assert load_settings() is load_settings()


def test_rejects_out_of_range_colour_channel() -> None:
    with pytest.raises(ValidationError):
        RenderConfig(referee_color_bgr=(300, -1, 0))


def test_switch_sides_need_more_than_half_in_one_colour() -> None:
    with pytest.raises(ValidationError):
        TrackingConfig(switch_min_side_share=0.5)


def test_tracking_requires_at_least_one_matched_frame() -> None:
    assert TrackingConfig().minimum_consecutive_frames == 2
    with pytest.raises(ValidationError):
        TrackingConfig(minimum_consecutive_frames=0)


@pytest.mark.parametrize("value", [-0.1, 1.1])
def test_rejects_keypoint_box_conf_out_of_range(value: float) -> None:
    with pytest.raises(ValidationError, match="keypoint_box_conf"):
        PitchConfig(keypoint_box_conf=value)


def test_keypoint_box_conf_bounds_are_inclusive() -> None:
    assert PitchConfig(keypoint_box_conf=0.0).keypoint_box_conf == 0.0
    assert PitchConfig(keypoint_box_conf=1.0).keypoint_box_conf == 1.0


def test_rejects_min_inliers_below_min_points() -> None:
    with pytest.raises(ValidationError):
        PitchConfig(min_points=6, min_inliers=4)


@pytest.mark.parametrize("value", [0.0, 1.1])
def test_rejects_min_inlier_ratio_out_of_range(value: float) -> None:
    with pytest.raises(ValidationError, match=r"min_inlier_ratio\n.*(greater|less) than"):
        PitchConfig(min_inlier_ratio=value)


def test_min_inlier_ratio_accepts_one() -> None:
    assert PitchConfig(min_inlier_ratio=1.0).min_inlier_ratio == 1.0


def test_rejects_unknown_field() -> None:
    with pytest.raises(ValidationError):
        MetricsConfig(max_speed=1)  # type: ignore[call-arg]


def test_rejects_detection_conf_not_below_high_conf_threshold() -> None:
    with pytest.raises(ValidationError, match=r"detection\.conf"):
        PipelineConfig(
            detection=DetectionConfig(conf=0.6),
            tracking=TrackingConfig(high_conf_det_threshold=0.6),
        )


def test_accepts_detection_conf_below_high_conf_threshold() -> None:
    PipelineConfig(
        detection=DetectionConfig(conf=0.5),
        tracking=TrackingConfig(high_conf_det_threshold=0.6),
    )


def test_yaml_file_overrides_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = tmp_path / "c.yaml"
    cfg.write_text("pipeline:\n  metrics:\n    max_speed_kmh: 41\n")
    monkeypatch.setenv("FUTBOL_EYE_CONFIG_FILE", str(cfg))
    assert Settings().pipeline.metrics.max_speed_kmh == 41.0
    assert Settings().pipeline.metrics.speed_window_s == 1.0


def test_env_overrides_yaml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = tmp_path / "c.yaml"
    cfg.write_text("pipeline:\n  metrics:\n    max_speed_kmh: 41\n")
    monkeypatch.setenv("FUTBOL_EYE_CONFIG_FILE", str(cfg))
    monkeypatch.setenv("FUTBOL_EYE_PIPELINE__METRICS__MAX_SPEED_KMH", "42")
    assert Settings().pipeline.metrics.max_speed_kmh == 42.0


def test_configs_pipeline_yaml_equals_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    path = Path(__file__).parents[2] / "configs" / "pipeline.yaml"
    assert path.is_file()
    monkeypatch.setenv("FUTBOL_EYE_CONFIG_FILE", str(path))
    assert Settings().pipeline == PipelineConfig()


def test_missing_config_file_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    missing = tmp_path / "nope.yaml"
    monkeypatch.setenv("FUTBOL_EYE_CONFIG_FILE", str(missing))
    with pytest.raises(FileNotFoundError, match=r"nope\.yaml"):
        Settings()


def test_siglip_revision_is_pinned_to_a_commit_sha() -> None:
    revision = Settings().models.siglip_revision
    assert revision is not None
    assert re.fullmatch(r"[0-9a-f]{40}", revision)
