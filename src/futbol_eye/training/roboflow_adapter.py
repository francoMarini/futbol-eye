"""Roboflow download adapter. Only module that imports ``roboflow`` (needs the train extra)."""

from pathlib import Path

from roboflow import Roboflow

from futbol_eye.training.config import DatasetSpec


def download_dataset(spec: DatasetSpec, dest: Path, api_key: str) -> Path:
    """Download the pinned dataset version into ``dest`` and return its directory.

    ``api_key`` is supplied by the caller from the environment (ROBOFLOW_API_KEY).
    """
    dest.mkdir(parents=True, exist_ok=True)
    project = Roboflow(api_key=api_key).workspace(spec.workspace).project(spec.project)
    dataset = project.version(spec.version).download(spec.format, location=str(dest))
    return Path(dataset.location)
