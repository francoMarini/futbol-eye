from __future__ import annotations

from fastapi.testclient import TestClient
from tests.api.support import EnvFactory


def test_healthz_200(make_env: EnvFactory) -> None:
    env = make_env(ping=lambda: False)
    assert env.client.get("/healthz").status_code == 200


def test_readyz_200_when_redis_up(make_env: EnvFactory) -> None:
    assert make_env().client.get("/readyz").status_code == 200


def test_readyz_503_when_redis_down(make_env: EnvFactory) -> None:
    response = make_env(ping=lambda: False).client.get("/readyz")
    assert response.status_code == 503
    assert response.headers["content-type"] == "application/problem+json"
    assert response.json()["status"] == 503


def test_readyz_503_when_ping_raises(make_env: EnvFactory) -> None:
    def boom() -> bool:
        raise ConnectionError("redis is down")

    response = make_env(ping=boom).client.get("/readyz")
    assert response.status_code == 503
    assert "redis is down" not in response.text


def test_lifespan_runs_and_shuts_down_cleanly(make_env: EnvFactory) -> None:
    env = make_env()
    with TestClient(env.app) as client:
        assert client.get("/healthz").status_code == 200
