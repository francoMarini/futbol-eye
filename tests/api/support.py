"""Wiring shared by the API tests."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from fakeredis import FakeRedis
from fastapi.testclient import TestClient
from rq import Queue

from futbol_eye.api.app import create_app
from futbol_eye.config import ApiConfig, QueueConfig, Settings, StorageConfig
from futbol_eye.worker.jobs import JobService
from futbol_eye.worker.store import LocalArtifactStore


class Env:
    """A wired API: fakeredis, a local store and a job service on an RQ queue."""

    def __init__(
        self, tmp_path: Path, *, api: ApiConfig, is_async: bool, ping: Callable[[], bool]
    ) -> None:
        self.settings = Settings(api=api, storage=StorageConfig(root=tmp_path / "data"))
        self.store = LocalArtifactStore(self.settings.storage.root)
        self.redis = FakeRedis()
        queue = Queue(connection=self.redis, is_async=is_async)
        self.jobs = JobService(queue, self.store, QueueConfig())
        self.app = create_app(self.settings, self.jobs, self.store, ping)
        self.client = TestClient(self.app, raise_server_exceptions=False)


EnvFactory = Callable[..., Env]
