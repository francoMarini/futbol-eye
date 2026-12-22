"""Periodic removal of expired job artifacts from the API process."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI

from futbol_eye.config import QueueConfig
from futbol_eye.worker.store import ArtifactStore

_log = structlog.get_logger(__name__)


def purge_once(store: ArtifactStore, ttl_s: float, now: float | None = None) -> int:
    """Remove jobs older than `ttl_s`; log and swallow failures. Returns how many were removed."""
    moment = time.time() if now is None else now
    try:
        removed = store.purge_older_than(ttl_s, moment)
    except Exception as exc:
        _log.error("purge_failed", error=f"{type(exc).__name__}: {exc}")
        return 0
    if removed:
        _log.info("purged_jobs", removed=removed)
    return removed


async def purge_loop(
    store: ArtifactStore,
    ttl_s: float,
    interval_s: float,
    clock: Callable[[], float] = time.time,
) -> None:
    """Purge every `interval_s` seconds until cancelled."""
    while True:
        await asyncio.to_thread(purge_once, store, ttl_s, clock())
        await asyncio.sleep(interval_s)


def purge_lifespan(
    store: ArtifactStore, cfg: QueueConfig
) -> Callable[[FastAPI], contextlib.AbstractAsyncContextManager[None]]:
    """FastAPI lifespan that runs the purge loop in the background and cancels it on shutdown."""

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        task = asyncio.create_task(purge_loop(store, cfg.job_ttl_s, cfg.purge_interval_s))
        try:
            yield
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    return lifespan
