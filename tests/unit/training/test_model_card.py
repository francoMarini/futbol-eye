from importlib import resources
from pathlib import Path

import pytest

from futbol_eye.training.config import TrainConfig, load_train_config
from futbol_eye.training.metrics import ClassMetrics, DetectionMetrics, PitchMetrics
from futbol_eye.training.model_card import (
    PROJECT_URL,
    TEMPLATE_NAME,
    format_metres,
    format_percent,
    load_template,
    render_model_card,
)

CONFIGS = Path(__file__).resolve().parents[3] / "configs" / "train"
WANDB_URL = "https://wandb.ai/futbol-eye/futbol-eye/runs/abc123"


@pytest.fixture
def detect_cfg() -> TrainConfig:
    return load_train_config(CONFIGS / "detect.yaml")


@pytest.fixture
def pitch_cfg() -> TrainConfig:
    return load_train_config(CONFIGS / "pitch.yaml")


@pytest.fixture
def detect_metrics() -> DetectionMetrics:
    return DetectionMetrics(
        map50=0.9123,
        map50_95=0.6012,
        per_class={
            "ball": ClassMetrics(map50=0.55, map50_95=0.25, precision=0.7, recall=0.4567),
            "player": ClassMetrics(map50=0.98, map50_95=0.75, precision=0.95, recall=0.96),
        },
        ball_recall=0.4567,
    )


@pytest.fixture
def pitch_metrics() -> PitchMetrics:
    return PitchMetrics(
        pose_map50=0.88,
        pose_map50_95=0.7,
        mean_reprojection_error_m=1.234,
        frames_with_homography=0.8125,
        per_keypoint_error_m=[0.5, None, 2.25],
    )


def test_card_has_intended_use_and_wandb_note(
    detect_cfg: TrainConfig, detect_metrics: DetectionMetrics
) -> None:
    card = render_model_card(detect_cfg, detect_metrics, WANDB_URL)
    assert "## Intended use" in card
    assert "betting" in card
    assert f"(`fliplr`): 0.5\n- Training run: {WANDB_URL}\n\nW&B logs scalar metrics only" in card
    assert "no dataset images are uploaded.\n\n## Intended use" in card


def test_card_without_a_wandb_url_does_not_mention_wandb(
    detect_cfg: TrainConfig, detect_metrics: DetectionMetrics
) -> None:
    card = render_model_card(detect_cfg, detect_metrics, "")
    assert "W&B" not in card
    assert "wandb" not in card.lower()
    assert "Training run" not in card
    assert "(`fliplr`): 0.5\n\n## Intended use" in card  # no gap where the lines were


def test_each_task_has_its_own_intended_use(
    detect_cfg: TrainConfig,
    detect_metrics: DetectionMetrics,
    pitch_cfg: TrainConfig,
    pitch_metrics: PitchMetrics,
) -> None:
    detect = render_model_card(detect_cfg, detect_metrics, "")
    pitch = render_model_card(pitch_cfg, pitch_metrics, "")
    assert "The model detects players, goalkeepers, referees and the ball in broadcast" in detect
    assert "pitch keypoints" not in detect
    assert "The model finds pitch keypoints in broadcast" in pitch
    assert "goalkeepers" not in pitch
    for card in (detect, pitch):
        assert "betting" in card
        assert "were not tested" not in card
        assert "- The scores above cover broadcast footage only." in card


def test_template_is_packaged() -> None:
    assert resources.files("futbol_eye.training.templates").joinpath(TEMPLATE_NAME).is_file()
    assert "${" in load_template()


def test_card_has_agpl_and_metrics(
    detect_cfg: TrainConfig, detect_metrics: DetectionMetrics
) -> None:
    card = render_model_card(detect_cfg, detect_metrics, WANDB_URL)
    assert card.startswith("---\n")
    assert "license: agpl-3.0" in card
    assert "library_name: ultralytics" in card
    assert "AGPL-3.0" in card
    assert "91.2 %" in card  # mAP50
    assert "45.7 %" in card  # ball recall
    assert "| ball |" in card
    assert "| player |" in card
    assert "- roboflow-jvuqo/football-players-detection-3zvbc" in card
    assert "object-detection" in card
    assert WANDB_URL in card
    assert "${" not in card


def test_card_states_hyperparameters_and_base_model(
    detect_cfg: TrainConfig, detect_metrics: DetectionMetrics
) -> None:
    card = render_model_card(detect_cfg, detect_metrics, WANDB_URL)
    assert "yolo26s.pt" in card
    for line in (
        "- Image size: 1280",
        "- Epochs: 100 (early stopping patience 20)",
        "- Batch size: 16",
        "- Seed: 0",
        "- Horizontal flip probability (`fliplr`): 0.5",
    ):
        assert line in card
    assert "version 20," in card


def test_card_links_to_the_project_repo(
    detect_cfg: TrainConfig, detect_metrics: DetectionMetrics
) -> None:
    card = render_model_card(detect_cfg, detect_metrics, WANDB_URL)
    assert PROJECT_URL == "https://github.com/francoMarini/futbol-eye"
    assert f"({PROJECT_URL})" in card


def test_card_states_publicly_available_not_open(
    detect_cfg: TrainConfig, detect_metrics: DetectionMetrics
) -> None:
    card = render_model_card(detect_cfg, detect_metrics, WANDB_URL)
    assert "publicly available" in card
    assert "open data" not in card.lower()


def test_card_mentions_dfl_provenance(
    detect_cfg: TrainConfig, detect_metrics: DetectionMetrics
) -> None:
    card = render_model_card(detect_cfg, detect_metrics, WANDB_URL)
    assert "DFL" in card
    assert "Competition-Use Only" in card
    assert "CC BY 4.0" in card
    assert "No images are redistributed" in card


def test_card_states_limitations(detect_cfg: TrainConfig, detect_metrics: DetectionMetrics) -> None:
    card = render_model_card(detect_cfg, detect_metrics, WANDB_URL)
    assert "broadcast" in card
    assert "no ground truth for speed" in card.lower()


def test_pitch_card_renders_homography_and_none_as_na(
    pitch_cfg: TrainConfig, pitch_metrics: PitchMetrics
) -> None:
    card = render_model_card(pitch_cfg, pitch_metrics, WANDB_URL)
    assert "keypoint-detection" in card
    assert "1.23 m" in card
    assert "81.2 %" in card
    assert "| 0 | 0.50 m |" in card
    assert "| 1 | n/a |" in card
    assert "| 2 | 2.25 m |" in card
    assert "football-field-detection-f07vi" in card


def test_pitch_card_none_error_is_not_zero(pitch_cfg: TrainConfig) -> None:
    metrics = PitchMetrics(
        pose_map50=0.5,
        pose_map50_95=0.4,
        mean_reprojection_error_m=None,
        frames_with_homography=0.0,
        per_keypoint_error_m=None,
    )
    card = render_model_card(pitch_cfg, metrics, WANDB_URL)
    assert "n/a (not measurable)" in card
    assert "0.00 m" not in card


def test_task_metrics_mismatch_is_rejected(
    detect_cfg: TrainConfig, pitch_metrics: PitchMetrics
) -> None:
    with pytest.raises(ValueError, match="metrics"):
        render_model_card(detect_cfg, pitch_metrics, WANDB_URL)


def test_formatters() -> None:
    assert format_percent(0.5) == "50.0 %"
    assert format_percent(None) == "n/a (not measurable)"
    assert format_metres(1.0) == "1.00 m"
    assert format_metres(None) == "n/a (not measurable)"
