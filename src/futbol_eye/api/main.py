"""Module-level app factory for uvicorn: reads the settings and wires Redis, RQ and storage."""

from __future__ import annotations

from fastapi import FastAPI
from redis import Redis
from redis.exceptions import RedisError
from rq import Queue

from futbol_eye.api.app import create_app
from futbol_eye.config import load_settings
from futbol_eye.worker.jobs import JobService
from futbol_eye.worker.store import LocalArtifactStore


def create_app_from_settings() -> FastAPI:
    """Build the API for the process settings (use with uvicorn `factory=True`)."""
    settings = load_settings()
    redis = Redis.from_url(settings.queue.redis_url)
    queue = Queue(settings.queue.queue_name, connection=redis)
    store = LocalArtifactStore(settings.storage.root)

    def redis_ping() -> bool:
        try:
            return bool(redis.ping())
        except RedisError:
            return False

    return create_app(settings, JobService(queue, store, settings.queue), store, redis_ping)
