"""The worker with real job processes, against a fake Redis served over TCP.

Each job runs in a new Python process, so these tests cover what that process does not get from
its parent. The jobs are stand-ins: no model is involved.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from fakeredis import TcpFakeServer
from redis import Redis
from rq import Queue
from rq.job import Job
from rq.job import JobStatus as RqStatus

from futbol_eye.config import QueueConfig
from futbol_eye.worker.jobs import JobService, JobStatus
from futbol_eye.worker.store import LocalArtifactStore

JOB = "a" * 32
OTHER = "b" * 32
DEADLINE_S = 30.0
LONG_S = 60  # a job that only ends when it is stopped
RUN_WORKER = """
import sys
from redis import Redis
from futbol_eye.logging import configure_logging
from futbol_eye.worker.rq_worker import JobWorker
url, level = sys.argv[1:]
configure_logging(level)
JobWorker(["analysis"], connection=Redis.from_url(url)).work(logging_level=level)
"""


def _wait_until(condition: Callable[[], bool], what: str) -> None:
    deadline = time.monotonic() + DEADLINE_S
    while not condition():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.02)


@dataclass
class _Stack:
    url: str
    redis: Redis
    queue: Queue
    store: LocalArtifactStore
    log: Path
    workers: list[subprocess.Popen[bytes]]

    @property
    def service(self) -> JobService:
        return JobService(self.queue, self.store, QueueConfig())

    def start_worker(self, level: str = "INFO") -> subprocess.Popen[bytes]:
        env = {
            **os.environ,
            "FUTBOL_EYE_LOG_LEVEL": level,
            "FUTBOL_EYE_STORAGE__ROOT": str(self.log.parent / "data"),
            # Not a SHA: building the components fails at once, with or without the ml extra.
            "FUTBOL_EYE_MODELS__DETECTOR_REVISION": "main",
        }
        with self.log.open("wb") as log:
            worker = subprocess.Popen(
                [sys.executable, "-c", RUN_WORKER, self.url, level],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        self.workers.append(worker)
        return worker

    def finish(self, worker: subprocess.Popen[bytes]) -> list[dict[str, Any]]:
        """Stop the worker with a warm shutdown and return its log, which must be all JSON."""
        worker.send_signal(signal.SIGTERM)
        assert worker.wait(DEADLINE_S) == 0
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def sleep_job(self, seconds: float, job_id: str = JOB, **options: Any) -> Job:
        """Enqueue a stand-in job that expires like the ones of `JobService.submit`."""
        ttl = QueueConfig().job_ttl_s
        return self.queue.enqueue(
            "time.sleep", seconds, job_id=job_id, result_ttl=ttl, failure_ttl=ttl, **options
        )


@pytest.fixture
def stack(tmp_path: Path) -> Iterator[_Stack]:
    server = TcpFakeServer(("127.0.0.1", 0))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"redis://127.0.0.1:{server.server_address[1]}/0"
    redis = Redis.from_url(url)
    running = _Stack(
        url,
        redis,
        Queue("analysis", connection=redis),
        LocalArtifactStore(tmp_path / "data"),
        tmp_path / "worker.log",
        [],
    )
    yield running
    for worker in running.workers:
        if worker.poll() is None:
            worker.kill()
            worker.wait()
    redis.close()
    server.shutdown()


def _wait_for_status(job: Job, status: RqStatus) -> None:
    _wait_until(lambda: job.get_status() is status, f"status {status.value}")


def test_failed_analysis_logs_json_and_reports_its_error(stack: _Stack) -> None:
    stack.store.upload_path(JOB).write_bytes(b"video")
    stack.service.submit(JOB)
    worker = stack.start_worker()
    _wait_for_status(Job.fetch(JOB, connection=stack.redis), RqStatus.FAILED)
    lines = stack.finish(worker)
    assert "job_failed" in {line["event"] for line in lines}
    assert any("exception raised while executing" in line["event"] for line in lines)
    view = stack.service.get(JOB)
    assert view is not None
    assert view.status is JobStatus.FAILED
    assert view.error is not None
    assert view.error.startswith(("ModuleNotFoundError: ", "ValueError: "))
    assert 0 < stack.redis.ttl(Job.key_for(JOB)) <= QueueConfig().job_ttl_s


@pytest.mark.parametrize(("level", "logged"), [("INFO", True), ("WARNING", False)])
def test_job_process_honours_the_log_level(stack: _Stack, level: str, logged: bool) -> None:
    worker = stack.start_worker(level)
    _wait_for_status(stack.sleep_job(0), RqStatus.FINISHED)
    events = [line["event"] for line in stack.finish(worker)]
    # RQ writes this line in the job process.
    assert any("Job OK" in event for event in events) is logged


def test_deleting_a_running_job_kills_its_process_and_not_the_worker(stack: _Stack) -> None:
    worker = stack.start_worker()
    job = stack.sleep_job(LONG_S)
    _wait_for_status(job, RqStatus.STARTED)
    assert stack.service.cancel_or_delete(JOB) is True
    assert stack.service.get(JOB) is None
    _wait_for_status(job, RqStatus.STOPPED)
    assert 0 < stack.redis.ttl(job.key) <= QueueConfig().job_ttl_s
    _wait_for_status(stack.sleep_job(0, OTHER), RqStatus.FINISHED)
    stack.finish(worker)


def test_deleting_a_job_whose_process_is_still_starting(stack: _Stack) -> None:
    """RQ marks a job started from its process: until then it reads as queued."""
    worker = stack.start_worker()
    job = stack.sleep_job(LONG_S)
    _wait_until(lambda: bool(job.get_executions()), "the worker to take the job")
    assert stack.service.cancel_or_delete(JOB) is True
    _wait_for_status(stack.sleep_job(0, OTHER), RqStatus.FINISHED)
    assert stack.service.get(JOB) is None
    assert stack.redis.keys(f"*{JOB}*") == []
    worker.send_signal(signal.SIGTERM)
    assert worker.wait(DEADLINE_S) == 0


def test_sigterm_lets_the_running_job_finish(stack: _Stack) -> None:
    worker = stack.start_worker()
    job = stack.sleep_job(2)
    _wait_for_status(job, RqStatus.STARTED)
    stack.finish(worker)
    assert job.get_status() is RqStatus.FINISHED


def test_job_timeout_applies_in_the_job_process(stack: _Stack) -> None:
    worker = stack.start_worker()
    job = stack.sleep_job(LONG_S, job_timeout=1)
    _wait_for_status(job, RqStatus.FAILED)
    stack.finish(worker)
    view = stack.service.get(JOB)
    assert view is not None
    assert view.error is not None
    assert "JobTimeoutException" in view.error


def test_a_job_process_that_dies_fails_its_job_and_not_the_worker(stack: _Stack) -> None:
    """As when the kernel kills it for memory: nothing in the job process can report it."""
    worker = stack.start_worker()
    job = stack.queue.enqueue("signal.raise_signal", int(signal.SIGKILL), job_id=JOB)
    _wait_for_status(job, RqStatus.FAILED)
    view = stack.service.get(JOB)
    assert view is not None
    assert view.status is JobStatus.FAILED
    assert view.error is not None
    assert "terminated unexpectedly" in view.error
    assert "signal 9" in view.error
    _wait_for_status(stack.sleep_job(0, OTHER), RqStatus.FINISHED)
    stack.finish(worker)
