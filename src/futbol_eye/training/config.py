"""Typed training configuration. No heavy imports: usable without the ``train`` extra."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveInt

# Roboflow export format strings. Ultralytics reads the same label layout from all of them.
# The exact YOLO26 string could not be confirmed against the Roboflow docs at implementation
# time, so we use the documented Ultralytics-compatible "yolov8" (it also covers keypoints).
DatasetFormat = Literal["yolov8", "yolov11"]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class DatasetSpec(_Frozen):
    """A pinned Roboflow Universe dataset version."""

    workspace: str
    project: str
    version: PositiveInt
    format: DatasetFormat = "yolov8"


class TrainConfig(_Frozen):
    task: Literal["detect", "pose"]
    base_model: str
    dataset: DatasetSpec
    imgsz: PositiveInt
    epochs: PositiveInt
    batch: PositiveInt
    patience: PositiveInt
    seed: int
    fliplr: float = Field(ge=0, le=1, description="Horizontal-flip probability.")
    wandb_project: str
    run_name: str
    hf_repo: str


def load_train_config(path: Path) -> TrainConfig:
    """Read and validate a training YAML file."""
    return TrainConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
