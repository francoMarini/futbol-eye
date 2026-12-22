import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from futbol_eye import components
from futbol_eye.config import Settings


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
    models = Settings().models
    components.download_weights(Settings())
    detector, pitch, (repo, revision, patterns, cache_dir) = downloads
    assert detector[::2] == (models.detector_repo, models.detector_revision)
    assert pitch[::2] == (models.pitch_repo, models.pitch_revision)
    assert (repo, revision, cache_dir) == (
        models.siglip_repo,
        models.siglip_revision,
        models.cache_dir,
    )
    assert {"config.json", "preprocessor_config.json", "*.safetensors"} <= set(patterns)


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
