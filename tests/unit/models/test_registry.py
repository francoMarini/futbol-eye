from pathlib import Path

import pytest

from futbol_eye.config import ModelsConfig
from futbol_eye.models.registry import resolve_models

DET_SHA = "a" * 40
PITCH_SHA = "b" * 40


class FakeDownloader:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, str, Path]] = []

    def __call__(self, repo_id: str, filename: str, revision: str, cache_dir: Path) -> Path:
        self.calls.append((repo_id, filename, revision, cache_dir))
        return cache_dir / repo_id / revision / filename


def _cfg(tmp_path: Path, **overrides: object) -> ModelsConfig:
    return ModelsConfig(cache_dir=tmp_path, **overrides)  # type: ignore[arg-type]


def test_hub_source_downloads_pinned_revisions(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, detector_revision=DET_SHA, pitch_enabled=True, pitch_revision=PITCH_SHA)
    dl = FakeDownloader()
    resolved = resolve_models(cfg, dl)
    assert dl.calls == [
        (cfg.detector_repo, "best.pt", DET_SHA, tmp_path),
        (cfg.pitch_repo, "best.pt", PITCH_SHA, tmp_path),
    ]
    assert resolved.detector == tmp_path / cfg.detector_repo / DET_SHA / "best.pt"
    assert resolved.pitch == tmp_path / cfg.pitch_repo / PITCH_SHA / "best.pt"
    assert resolved.detector_source == "hub"


@pytest.mark.parametrize("revision", [PITCH_SHA, None, "main"])
def test_disabled_pitch_is_not_downloaded(tmp_path: Path, revision: str | None) -> None:
    dl = FakeDownloader()
    cfg = _cfg(tmp_path, detector_revision=DET_SHA, pitch_revision=revision)
    assert resolve_models(cfg, dl).pitch is None
    assert dl.calls == [(cfg.detector_repo, "best.pt", DET_SHA, tmp_path)]


def test_enabled_pitch_requires_pitch_revision(tmp_path: Path) -> None:
    dl = FakeDownloader()
    cfg = _cfg(tmp_path, detector_revision=DET_SHA, pitch_enabled=True, pitch_revision=None)
    with pytest.raises(ValueError, match="FUTBOL_EYE_MODELS__PITCH_REVISION"):
        resolve_models(cfg, dl)
    assert dl.calls == []


def test_coco_source_has_no_pitch_model(tmp_path: Path) -> None:
    dl = FakeDownloader()
    resolved = resolve_models(_cfg(tmp_path, detector_source="coco"), dl)
    assert resolved.detector == tmp_path / "yolo26n.pt"
    assert resolved.pitch is None
    assert resolved.detector_source == "coco"
    assert dl.calls == []


def test_coco_source_rejects_an_enabled_pitch_model(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, detector_source="coco", pitch_enabled=True)
    with pytest.raises(ValueError, match=r"FUTBOL_EYE_MODELS__PITCH_ENABLED.*coco"):
        resolve_models(cfg, FakeDownloader())


@pytest.mark.parametrize("revision", ["main", "abc123", "A" * 40, "g" * 40, "a" * 39, "a" * 41])
def test_rejects_branch_name_revision(tmp_path: Path, revision: str) -> None:
    with pytest.raises(ValueError, match="40"):
        resolve_models(_cfg(tmp_path, detector_revision=revision), FakeDownloader())


def test_rejects_bad_pitch_revision(tmp_path: Path) -> None:
    dl = FakeDownloader()
    cfg = _cfg(tmp_path, detector_revision=DET_SHA, pitch_enabled=True, pitch_revision="main")
    with pytest.raises(ValueError, match=r"pitch revision must be a 40"):
        resolve_models(cfg, dl)
    assert dl.calls == []


def test_hub_source_requires_detector_revision(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="FUTBOL_EYE_MODELS__DETECTOR_REVISION"):
        resolve_models(_cfg(tmp_path, detector_revision=None), FakeDownloader())
