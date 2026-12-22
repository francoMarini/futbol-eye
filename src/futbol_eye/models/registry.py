"""Resolve model weight files from the configuration."""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from futbol_eye.config import DetectorSource, ModelsConfig

_SHA_RE = re.compile(r"[0-9a-f]{40}")


class WeightsDownloadError(RuntimeError):
    """The Hub refused a download or could not be reached; the message is one line."""


class Downloader(Protocol):
    """Fetch one file of a Hub repo at a revision and return its local path."""

    def __call__(self, repo_id: str, filename: str, revision: str, cache_dir: Path) -> Path: ...


@dataclass(frozen=True)
class ResolvedModels:
    """Local paths of the weights to load. `pitch` is None in degraded mode."""

    detector: Path
    pitch: Path | None
    detector_source: DetectorSource


def _check_sha(revision: str, what: str) -> str:
    if not _SHA_RE.fullmatch(revision):
        raise ValueError(
            f"{what} revision must be a 40-character lowercase hex commit SHA, got {revision!r}"
        )
    return revision


def resolve_models(cfg: ModelsConfig, download: Downloader) -> ResolvedModels:
    """Return local weight paths, downloading Hub files at their pinned revisions.

    With the `coco` source the detector is the COCO-pretrained file (Ultralytics fetches it by
    name) and there is no pitch model. With the `hub` source an unset pitch revision gives
    `pitch=None` (degraded mode), while an unset detector revision is an error.
    """
    if cfg.detector_source == "coco":
        return ResolvedModels(
            detector=cfg.cache_dir / cfg.coco_detector_file,
            pitch=None,
            detector_source="coco",
        )
    if cfg.detector_revision is None:
        raise ValueError(
            "the hub detector source needs a pinned detector revision: set "
            "FUTBOL_EYE_MODELS__DETECTOR_REVISION to a 40-character commit SHA, "
            "or use the coco source"
        )
    detector_rev = _check_sha(cfg.detector_revision, "detector")
    pitch_rev = None if cfg.pitch_revision is None else _check_sha(cfg.pitch_revision, "pitch")
    detector = download(cfg.detector_repo, cfg.detector_file, detector_rev, cfg.cache_dir)
    pitch = (
        None
        if pitch_rev is None
        else download(cfg.pitch_repo, cfg.pitch_file, pitch_rev, cfg.cache_dir)
    )
    return ResolvedModels(detector=detector, pitch=pitch, detector_source="hub")
