"""Roboflow download adapter. Only module that imports ``roboflow`` (needs the train extra)."""

from pathlib import Path

from roboflow import Roboflow

from futbol_eye.training.config import DatasetSpec
from futbol_eye.training.datasets import mark_downloaded, needs_download


def download_dataset(spec: DatasetSpec, dest: Path, api_key: str) -> Path:
    """Download the pinned dataset version into ``dest`` and return its directory.

    ``api_key`` is supplied by the caller from the environment (ROBOFLOW_API_KEY).
    """
    project = Roboflow(api_key=api_key).workspace(spec.workspace).project(spec.project)
    # Roboflow's ``Version.download`` returns without downloading when ``location`` already
    # exists and ``overwrite`` is false, so never create ``dest`` beforehand. ``overwrite``
    # is true until our marker proves a previous download finished, which also repairs a
    # partial download left by a dropped session.
    dataset = project.version(spec.version).download(
        spec.format, location=str(dest), overwrite=needs_download(dest)
    )
    mark_downloaded(dest)
    return Path(dataset.location)
