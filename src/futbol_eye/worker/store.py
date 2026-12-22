"""Artifact store: where the API and the worker exchange uploads and results.

Each job owns one directory `<root>/<job_id>` holding the upload and the pipeline outputs.
The API and the worker share the root through a volume (see ADR 0004).
"""

from __future__ import annotations

import os
import re
import shutil
from enum import StrEnum
from pathlib import Path
from typing import Protocol

_JOB_ID_RE = re.compile(r"[0-9a-f]{32}")
UPLOAD_NAME = "upload"


class ArtifactName(StrEnum):
    """File names of the pipeline outputs inside a job directory."""

    ANNOTATED = "annotated.mp4"
    RADAR = "radar.json"
    STATS = "stats.json"
    HEATMAP = "heatmap.png"


class ArtifactStore(Protocol):
    """Storage of job uploads and artifacts."""

    def upload_path(self, job_id: str) -> Path:
        """Return where to write the upload, creating the job directory."""
        ...

    def job_dir(self, job_id: str) -> Path:
        """Return the job directory (not created)."""
        ...

    def artifact(self, job_id: str, name: ArtifactName) -> Path | None:
        """Return the artifact file, or None when it does not exist."""
        ...

    def delete(self, job_id: str) -> None:
        """Remove everything stored for the job. A missing job is a no-op."""
        ...

    def purge_older_than(self, seconds: float, now: float) -> int:
        """Remove jobs untouched since before `now - seconds`; return how many."""
        ...


def _check_job_id(job_id: str) -> str:
    if not _JOB_ID_RE.fullmatch(job_id):
        raise ValueError(f"invalid job id {job_id!r}: expected 32 lowercase hex characters")
    return job_id


def _last_modified(job_dir: Path) -> float:
    """Newest `st_mtime` of the directory and of everything inside it."""
    newest = job_dir.stat().st_mtime
    for dirpath, dirnames, filenames in os.walk(job_dir):
        for name in (*dirnames, *filenames):
            try:
                newest = max(newest, os.lstat(os.path.join(dirpath, name)).st_mtime)
            except FileNotFoundError:
                continue
    return newest


class LocalArtifactStore:
    """Artifact store on a local or shared-volume directory."""

    def __init__(self, root: Path) -> None:
        self._root = root

    def job_dir(self, job_id: str) -> Path:
        return self._root / _check_job_id(job_id)

    def upload_path(self, job_id: str) -> Path:
        job_dir = self.job_dir(job_id)
        job_dir.mkdir(parents=True, exist_ok=True)
        return job_dir / UPLOAD_NAME

    def artifact(self, job_id: str, name: ArtifactName) -> Path | None:
        path = self.job_dir(job_id) / name.value
        return path if path.is_file() else None

    def delete(self, job_id: str) -> None:
        self._remove(self.job_dir(job_id))

    def purge_older_than(self, seconds: float, now: float) -> int:
        cutoff = now - seconds
        try:
            entries = list(self._root.iterdir())
        except FileNotFoundError:
            return 0
        removed = 0
        for entry in entries:
            if not _JOB_ID_RE.fullmatch(entry.name) or entry.is_symlink() or not entry.is_dir():
                continue
            try:
                if _last_modified(entry) < cutoff:
                    self._remove(entry)
                    removed += 1
            except FileNotFoundError:
                continue  # removed concurrently
        return removed

    @staticmethod
    def _remove(job_dir: Path) -> None:
        if job_dir.is_symlink():
            job_dir.unlink()  # drop the link, never what it points to
        else:
            shutil.rmtree(job_dir, ignore_errors=True)
