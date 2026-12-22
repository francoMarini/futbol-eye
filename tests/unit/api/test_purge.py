from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest

from futbol_eye.api.purge import purge_loop, purge_once
from futbol_eye.worker.store import LocalArtifactStore

JOB = "a" * 32
TTL = 100.0


def _aged_job(store: LocalArtifactStore, age: float, now: float) -> None:
    d = store.job_dir(JOB)
    d.mkdir(parents=True)
    f = d / "upload"
    f.write_bytes(b"x")
    os.utime(f, (now - age, now - age))
    os.utime(d, (now - age, now - age))


def test_purge_once_removes_expired_jobs(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path)
    _aged_job(store, age=TTL + 50, now=1_000_000.0)
    assert purge_once(store, TTL, now=1_000_000.0) == 1
    assert not store.job_dir(JOB).exists()


def test_purge_once_swallows_and_logs_errors(tmp_path: Path) -> None:
    class Broken(LocalArtifactStore):
        def purge_older_than(self, seconds: float, now: float) -> int:
            raise OSError("disk gone")

    assert purge_once(Broken(tmp_path), TTL, now=0.0) == 0


def test_purge_loop_runs_periodically_and_survives_errors(tmp_path: Path) -> None:
    calls: list[float] = []

    class Flaky(LocalArtifactStore):
        def purge_older_than(self, seconds: float, now: float) -> int:
            calls.append(now)
            if len(calls) == 1:
                raise OSError("transient")
            return 0

    async def scenario() -> None:
        task = asyncio.create_task(purge_loop(Flaky(tmp_path), TTL, interval_s=0.01))
        for _ in range(200):
            if len(calls) >= 3:
                break
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    assert len(calls) >= 3
