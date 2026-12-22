from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from tests.api.support import Env, EnvFactory

from futbol_eye.api import validation
from futbol_eye.config import ApiConfig, Settings
from futbol_eye.domain.artifacts import ArtifactName
from futbol_eye.worker import jobs

SyntheticVideoFactory = Callable[..., Path]


@pytest.fixture(autouse=True)
def fake_pipeline(monkeypatch: pytest.MonkeyPatch) -> None:
    """The worker side: settings and components are faked, the pipeline writes dummy outputs."""
    monkeypatch.setattr(jobs, "load_settings", lambda: _current[0])
    monkeypatch.setattr(jobs, "build_components", lambda settings: object())

    def fake(video: Path, out_dir: Path, components: Any, cfg: Any, progress: Any = None) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        for name in ArtifactName:
            (out_dir / name.value).write_bytes(b"x" * 10)
        if progress is not None:
            progress(1.0)

    monkeypatch.setattr(jobs, "analyze_clip", fake)


@pytest.fixture(autouse=True)
def constant_frame_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every upload passes the ffprobe check, so that these tests need no ffmpeg."""
    monkeypatch.setattr(validation, "check_constant_frame_rate", lambda *_: None)


_current: list[Settings] = []


@pytest.fixture
def make_env(tmp_path: Path) -> EnvFactory:
    def make(
        *,
        api: ApiConfig | None = None,
        is_async: bool = False,
        ping: Callable[[], bool] = lambda: True,
    ) -> Env:
        env = Env(tmp_path, api=api or ApiConfig(), is_async=is_async, ping=ping)
        _current[:] = [env.settings]
        return env

    return make


@pytest.fixture
def env(make_env: EnvFactory) -> Env:
    return make_env()


@pytest.fixture
def video_bytes(synthetic_video: SyntheticVideoFactory) -> bytes:
    return synthetic_video().read_bytes()
