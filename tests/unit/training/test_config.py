from pathlib import Path

import pytest
from pydantic import ValidationError

from futbol_eye.training.config import TrainConfig, load_train_config

CONFIGS = Path(__file__).resolve().parents[3] / "configs" / "train"


def test_detect_config_values() -> None:
    cfg = load_train_config(CONFIGS / "detect.yaml")
    assert cfg.task == "detect"
    assert cfg.imgsz == 1280
    assert cfg.base_model == "yolo26s.pt"
    assert cfg.dataset.project == "football-players-detection-3zvbc"
    assert cfg.dataset.workspace == "roboflow-jvuqo"
    assert cfg.dataset.version == 20
    assert cfg.dataset.format == "yolo26"


def test_pitch_config_values() -> None:
    cfg = load_train_config(CONFIGS / "pitch.yaml")
    assert cfg.task == "pose"
    assert cfg.imgsz == 640
    assert cfg.base_model == "yolo26n-pose.pt"
    assert cfg.dataset.project == "football-field-detection-f07vi"
    assert cfg.dataset.version == 18
    assert cfg.dataset.format == "yolo26"
    assert cfg.fliplr == 0.5


def test_unknown_field_is_rejected(tmp_path: Path) -> None:
    text = (CONFIGS / "detect.yaml").read_text() + "bogus: 1\n"
    path = tmp_path / "bad.yaml"
    path.write_text(text)
    with pytest.raises(ValidationError):
        load_train_config(path)


def test_fliplr_must_be_a_probability() -> None:
    data = load_train_config(CONFIGS / "pitch.yaml").model_dump()
    data["fliplr"] = 1.5
    with pytest.raises(ValidationError):
        TrainConfig.model_validate(data)
