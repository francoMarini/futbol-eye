"""Ultralytics training adapter. Only module that imports ``ultralytics`` (train extra)."""

import re
from pathlib import Path

import torch
import wandb
from ultralytics import YOLO, settings

from futbol_eye.training.config import TrainConfig
from futbol_eye.training.resume import is_complete, mark_complete, resolve_resume

WANDB_ID_MAX_LEN = 64  # W&B rejects run ids longer than this


def _has_resume_state(ckpt_path: Path) -> bool:
    """True if the checkpoint still carries optimizer/epoch state (an unfinished run).

    Ultralytics strips both from ``last.pt`` when training ends; resuming such a file
    would silently start a fresh training.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    return bool(ckpt.get("optimizer") is not None and ckpt.get("epoch", -1) >= 0)


def train(cfg: TrainConfig, data_yaml: Path, runs_root: Path) -> Path:
    """Train (or resume) a YOLO model and return the path of ``best.pt``.

    The run lives in ``runs_root / cfg.run_name``. The Colab notebook passes a Google
    Drive path as ``runs_root`` so that a disconnected session can resume; nothing is
    hardcoded here.

    A finished run (``best.pt`` plus ``.complete``) is never retrained. If ``best.pt``
    exists without the marker and ``last.pt`` has no optimizer/epoch state, the session
    died after training ended: the marker is written and ``best.pt`` is returned.

    A resume needs the dataset at the same path as the first run, because the checkpoint
    stores the data yaml path. The notebook must download it to a fixed path.

    W&B is enabled through ``ultralytics.settings``; ``WANDB_API_KEY`` is read from the
    environment. The W&B run is initialised here with the configured project and a stable
    id derived from ``run_name`` (``resume="allow"``), so a resumed session continues the
    same W&B run and Ultralytics logs into it. Only scalar metrics reach W&B, because
    ``plots=False`` stops Ultralytics from creating images of dataset frames.

    Known gap: if a session dies during Ultralytics' final validation after early stopping,
    ``last.pt`` may still hold optimizer state. A rerun then resumes it and may train further
    epochs instead of stopping. This is rare and harmless to the result, so it is not handled.
    """
    run_dir = runs_root / cfg.run_name
    best = run_dir / "weights" / "best.pt"
    if is_complete(run_dir):
        return best

    resume_ckpt = resolve_resume(run_dir)
    if resume_ckpt is not None and best.is_file() and not _has_resume_state(resume_ckpt):
        mark_complete(run_dir)
        return best

    settings.update({"wandb": True})
    started_run = wandb.run is None  # only finish a run this function started
    wandb.init(
        project=cfg.wandb_project,
        name=cfg.run_name,
        id=re.sub(r"[^A-Za-z0-9_-]", "-", cfg.run_name)[:WANDB_ID_MAX_LEN],
        resume="allow",
    )
    try:
        if resume_ckpt is not None:
            YOLO(str(resume_ckpt)).train(resume=True)
        else:
            YOLO(cfg.base_model).train(
                data=str(data_yaml),
                project=str(runs_root),
                name=cfg.run_name,
                exist_ok=True,
                imgsz=cfg.imgsz,
                epochs=cfg.epochs,
                batch=cfg.batch,
                patience=cfg.patience,
                seed=cfg.seed,
                fliplr=cfg.fliplr,
                # No plots: Ultralytics would save training mosaics of dataset frames and
                # the W&B callback would upload them to a public project. The frames are
                # "Competition-Use Only" (ADR 0002). Stored in the checkpoint, so a resume
                # keeps it.
                plots=False,
            )
    finally:
        if started_run:
            wandb.finish()

    if not best.is_file():
        raise FileNotFoundError(f"Training finished but {best} is missing")
    mark_complete(run_dir)
    return best
