"""Ultralytics training adapter. Only module that imports ``ultralytics`` (train extra)."""

import os
from pathlib import Path

from ultralytics import YOLO, settings

from futbol_eye.training.config import TrainConfig
from futbol_eye.training.resume import mark_complete, resolve_resume


def train(cfg: TrainConfig, data_yaml: Path, runs_root: Path) -> Path:
    """Train (or resume) a YOLO model and return the path of ``best.pt``.

    The run lives in ``runs_root / cfg.run_name``. The Colab notebook passes a Google
    Drive path as ``runs_root`` so that a disconnected session can resume; nothing is
    hardcoded here. W&B is enabled through ``ultralytics.settings``; Ultralytics reads
    ``WANDB_API_KEY`` from the environment, and the W&B project comes from the
    ``WANDB_PROJECT`` env var, set from ``cfg.wandb_project``.
    """
    settings.update({"wandb": True})
    os.environ["WANDB_PROJECT"] = cfg.wandb_project
    run_dir = runs_root / cfg.run_name

    resume_ckpt = resolve_resume(run_dir)
    if resume_ckpt is not None:
        YOLO(str(resume_ckpt)).train(resume=True)
    else:
        YOLO(cfg.base_model).train(
            data=str(data_yaml),
            project=str(runs_root),
            name=cfg.run_name,
            imgsz=cfg.imgsz,
            epochs=cfg.epochs,
            batch=cfg.batch,
            patience=cfg.patience,
            seed=cfg.seed,
            fliplr=cfg.fliplr,
        )

    best = run_dir / "weights" / "best.pt"
    if not best.is_file():
        raise FileNotFoundError(f"Training finished but {best} is missing")
    mark_complete(run_dir)
    return best
