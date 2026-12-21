"""Typed training configuration. No heavy imports: usable without the ``train`` extra."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveInt

# Roboflow export format strings. "yolo26" is the string used by Roboflow's own notebook
# roboflow/notebooks: train-yolo26-object-detection-on-custom-dataset.ipynb
# (version.download("yolo26")). "yolov8" stays accepted as an Ultralytics-compatible fallback.
DatasetFormat = Literal["yolo26", "yolov8"]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class DatasetSpec(_Frozen):
    """A pinned Roboflow Universe dataset version."""

    workspace: str
    project: str
    version: PositiveInt
    format: DatasetFormat = "yolo26"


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
