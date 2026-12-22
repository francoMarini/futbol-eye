from __future__ import annotations

from pathlib import Path

import pytest
from fakeredis import FakeRedis
from fastapi.testclient import TestClient
from redis.exceptions import ConnectionError as RedisConnectionError

from futbol_eye.api import main
from futbol_eye.config import Settings


def test_app_factory_wires_redis_queue_and_store(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    urls: list[str] = []
    fake = FakeRedis()

    class FakeRedisClass:
        @staticmethod
        def from_url(url: str) -> FakeRedis:
            urls.append(url)
            return fake

    settings = Settings(
        queue={"redis_url": "redis://example:1/3", "queue_name": "q-test"},  # type: ignore[arg-type]
        storage={"root": tmp_path / "data"},  # type: ignore[arg-type]
    )
    monkeypatch.setattr(main, "Redis", FakeRedisClass)
    monkeypatch.setattr(main, "load_settings", lambda: settings)
    app = main.create_app_from_settings()
    client = TestClient(app)
    assert urls == ["redis://example:1/3"]
    assert client.get("/readyz").status_code == 200
    assert client.get("/v1/jobs/" + "a" * 32).status_code == 404


def test_readyz_503_when_redis_unreachable(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    class Down(FakeRedis):
        def ping(self, *a: object, **k: object) -> bool:  # type: ignore[override]
            raise RedisConnectionError("down")

    monkeypatch.setattr(main, "Redis", type("R", (), {"from_url": staticmethod(lambda u: Down())}))
    monkeypatch.setattr(
        main,
        "load_settings",
        lambda: Settings(storage={"root": tmp_path}),  # type: ignore[arg-type]
    )
    assert TestClient(main.create_app_from_settings()).get("/readyz").status_code == 503
