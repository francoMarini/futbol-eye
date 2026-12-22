import sys
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import MagicMock

import pytest

from futbol_eye import components
from futbol_eye.config import ModelsConfig, Settings

ADAPTER_MODULES = (
    "detection.ultralytics_detector",
    "pitch.ultralytics_keypoints",
    "teams.siglip",
    "teams.umap_reducer",
    "tracking.bytetrack",
)


@pytest.fixture
def downloads(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, ...]]:
    """A fake `ml` extra: every module is found, and downloads are recorded."""
    calls: list[tuple[Any, ...]] = []

    def hub_download(repo_id: str, filename: str, revision: str, cache_dir: Path) -> Path:
        calls.append((repo_id, filename, revision, cache_dir))
        return cache_dir / filename

    module = ModuleType("futbol_eye.models.hf_download")
    vars(module).update(hub_download=hub_download, hub_snapshot=lambda *args: calls.append(args))
    monkeypatch.setitem(sys.modules, "futbol_eye.models.hf_download", module)
    monkeypatch.setattr(components, "find_spec", lambda _: object())
    return calls


def test_download_weights_fetches_every_pinned_model(downloads: list[tuple[Any, ...]]) -> None:
    models = ModelsConfig(pitch_enabled=True)
    components.download_weights(Settings(models=models))
    detector, pitch, (repo, revision, patterns, cache_dir) = downloads
    assert detector[::2] == (models.detector_repo, models.detector_revision)
    assert pitch[::2] == (models.pitch_repo, models.pitch_revision)
    assert (repo, revision, cache_dir) == (
        models.siglip_repo,
        models.siglip_revision,
        models.cache_dir,
    )
    assert {"config.json", "preprocessor_config.json", "*.safetensors"} <= set(patterns)


def test_download_weights_skips_the_disabled_pitch_model(downloads: list[tuple[Any, ...]]) -> None:
    models = Settings().models
    components.download_weights(Settings())
    assert [call[0] for call in downloads] == [models.detector_repo, models.siglip_repo]


@pytest.fixture
def adapters(downloads: list[tuple[Any, ...]], monkeypatch: pytest.MonkeyPatch) -> None:
    """Stand-ins for the adapter modules, which import the `ml` extra."""
    for name in ADAPTER_MODULES:
        monkeypatch.setitem(sys.modules, f"futbol_eye.{name}", MagicMock())


@pytest.mark.usefixtures("adapters")
@pytest.mark.parametrize("source", ["hub", "coco"])
def test_build_components_without_pitch_model(source: Any) -> None:
    built = components.build_components(Settings(models=ModelsConfig(detector_source=source)))
    assert built.keypoints is None
    assert built.model_revisions["pitch"] == "disabled"


@pytest.mark.usefixtures("adapters")
def test_build_components_with_pitch_model() -> None:
    models = ModelsConfig(pitch_enabled=True)
    built = components.build_components(Settings(models=models))
    assert built.keypoints is not None
    assert built.model_revisions["pitch"] == f"{models.pitch_repo}@{models.pitch_revision}"


def test_download_weights_needs_the_ml_extra(
    downloads: list[tuple[Any, ...]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(components, "find_spec", lambda name: None if name == "umap" else object())
    with pytest.raises(ModuleNotFoundError, match="umap"):
        components.download_weights(Settings())
    assert downloads == []


def test_download_weights_rejects_an_unpinned_revision_before_downloading(
    downloads: list[tuple[Any, ...]],
) -> None:
    settings = Settings(models={"detector_revision": "main"})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="40-character"):
        components.download_weights(settings)
    assert downloads == []
