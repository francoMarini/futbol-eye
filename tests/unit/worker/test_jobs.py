from __future__ import annotations

import sys
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fakeredis import FakeRedis
from rq import Queue
from rq.exceptions import InvalidJobOperation
from rq.job import Job
from rq.job import JobStatus as RqStatus
from rq.results import Result

from futbol_eye.config import QueueConfig, Settings, StorageConfig
from futbol_eye.domain.artifacts import ArtifactName
from futbol_eye.worker import jobs
from futbol_eye.worker.jobs import JobService, JobStatus, JobView
from futbol_eye.worker.store import LocalArtifactStore

JOB = "a" * 32
OTHER = "b" * 32


class _FakeComponents:
    pass


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(storage=StorageConfig(root=tmp_path / "data"))


@pytest.fixture
def store(settings: Settings) -> LocalArtifactStore:
    return LocalArtifactStore(settings.storage.root)


@pytest.fixture
def redis() -> FakeRedis:
    return FakeRedis()


@pytest.fixture(autouse=True)
def runtime_calls(monkeypatch: pytest.MonkeyPatch, settings: Settings) -> dict[str, int]:
    """Fake settings loading and component building; count the builds."""
    calls = {"load": 0, "build": 0}

    def fake_load() -> Settings:
        calls["load"] += 1
        return settings

    def fake_build(received: Settings) -> Any:
        assert received is settings
        calls["build"] += 1
        return _FakeComponents()

    monkeypatch.setattr(jobs, "load_settings", fake_load)
    monkeypatch.setattr(jobs, "build_components", fake_build)
    monkeypatch.setattr(jobs, "_settings", None)
    monkeypatch.setattr(jobs, "_components", None)
    return calls


def _write_outputs(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ArtifactName:
        (out_dir / name.value).write_text("x")


def _fake_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    steps: list[float] | None = None,
    fail_after_partial: bool = False,
) -> list[tuple[Path, Path, Any, Any]]:
    seen: list[tuple[Path, Path, Any, Any]] = []

    def fake(
        video: Path,
        out_dir: Path,
        components: Any,
        cfg: Any,
        progress: Callable[[float], None] = lambda _: None,
    ) -> None:
        seen.append((video, out_dir, components, cfg))
        out_dir.mkdir(parents=True, exist_ok=True)
        for value in steps or [0.5]:
            progress(value)
        if fail_after_partial:
            (out_dir / ArtifactName.ANNOTATED.value).write_text("partial")
            raise RuntimeError("boom\nsecond line")
        _write_outputs(out_dir)
        progress(1.0)

    monkeypatch.setattr(jobs, "analyze_clip", fake)
    return seen


def _service(redis: FakeRedis, store: LocalArtifactStore, *, is_async: bool) -> JobService:
    return JobService(Queue(connection=redis, is_async=is_async), store, QueueConfig())


def _upload(store: LocalArtifactStore, job_id: str = JOB) -> Path:
    path = store.upload_path(job_id)
    path.write_bytes(b"video")
    return path


def test_submit_then_succeeded_with_artifacts(
    redis: FakeRedis,
    store: LocalArtifactStore,
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _fake_pipeline(monkeypatch)
    upload = _upload(store)
    service = _service(redis, store, is_async=False)
    service.submit(JOB)
    view = service.get(JOB)
    assert view == JobView(
        id=JOB,
        status=JobStatus.SUCCEEDED,
        progress=1.0,
        error=None,
        artifacts=tuple(ArtifactName),
    )
    video, out_dir, _, cfg = seen[0]
    assert (video, out_dir) == (upload, store.job_dir(JOB))
    assert cfg is settings.pipeline


def test_components_and_settings_are_built_once(
    redis: FakeRedis,
    store: LocalArtifactStore,
    monkeypatch: pytest.MonkeyPatch,
    runtime_calls: dict[str, int],
) -> None:
    _fake_pipeline(monkeypatch)
    service = _service(redis, store, is_async=False)
    for job_id in (JOB, OTHER):
        _upload(store, job_id)
        service.submit(job_id)
    assert runtime_calls == {"load": 1, "build": 1}


def test_enqueue_options(redis: FakeRedis, store: LocalArtifactStore) -> None:
    cfg = QueueConfig(job_timeout_s=123, job_ttl_s=456)
    queue = Queue(connection=redis, is_async=True)
    JobService(queue, store, cfg).submit(JOB)
    job = Job.fetch(JOB, connection=redis)
    assert job.func_name == "futbol_eye.worker.jobs.run_analysis"
    assert job.args == (JOB,)
    assert (job.timeout, job.result_ttl, job.failure_ttl, job.ttl) == (123, 456, 456, 456)


def test_queued_job_expires_with_the_job_ttl(redis: FakeRedis, store: LocalArtifactStore) -> None:
    cfg = QueueConfig(job_ttl_s=456)
    JobService(Queue(connection=redis, is_async=True), store, cfg).submit(JOB)
    assert 0 < redis.ttl(Job.key_for(JOB)) <= cfg.job_ttl_s


def test_progress_recorded(
    redis: FakeRedis, store: LocalArtifactStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_pipeline(monkeypatch, steps=[0.25])
    _upload(store)
    saved: list[float] = []
    original = Job.save_meta

    def spy(self: Job) -> None:
        saved.append(self.meta["progress"])
        original(self)

    monkeypatch.setattr(Job, "save_meta", spy)
    _service(redis, store, is_async=False).submit(JOB)
    assert saved == [0.25, 1.0]


def test_progress_writes_are_throttled(
    redis: FakeRedis, store: LocalArtifactStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    steps = [i / 1000 for i in range(1, 1000)]
    _fake_pipeline(monkeypatch, steps=steps)
    _upload(store)
    saved: list[float] = []
    original = Job.save_meta

    def spy(self: Job) -> None:
        saved.append(self.meta["progress"])
        original(self)

    monkeypatch.setattr(Job, "save_meta", spy)
    _service(redis, store, is_async=False).submit(JOB)
    step = QueueConfig().progress_step
    assert saved[-1] == 1.0
    assert len(saved) < 120
    gaps = [b - a for a, b in pairwise(saved[:-1])]
    assert all(gap >= step - 1e-9 for gap in gaps)


def test_view_reports_running_progress(redis: FakeRedis, store: LocalArtifactStore) -> None:
    service = _service(redis, store, is_async=True)
    service.submit(JOB)
    job = Job.fetch(JOB, connection=redis)
    job.meta["progress"] = 0.4
    job.save_meta()
    job.set_status(RqStatus.STARTED)
    view = service.get(JOB)
    assert view is not None
    assert (view.status, view.progress, view.artifacts) == (JobStatus.RUNNING, 0.4, ())


def test_unknown_job_is_none(redis: FakeRedis, store: LocalArtifactStore) -> None:
    service = _service(redis, store, is_async=True)
    assert service.get(JOB) is None
    assert service.cancel_or_delete(JOB) is False


def test_invalid_job_id_is_rejected(redis: FakeRedis, store: LocalArtifactStore) -> None:
    service = _service(redis, store, is_async=True)
    for call in (service.submit, service.get, service.cancel_or_delete):
        with pytest.raises(ValueError, match="invalid job id"):
            call("../x")


def test_cancel_queued_job(redis: FakeRedis, store: LocalArtifactStore) -> None:
    _upload(store)
    service = _service(redis, store, is_async=True)
    service.submit(JOB)
    assert service.get(JOB) is not None
    assert service.cancel_or_delete(JOB) is True
    assert service.get(JOB) is None
    assert Queue(connection=redis).count == 0
    assert not store.job_dir(JOB).exists()


def test_job_failure_marks_failed_and_cleans_artifacts(
    redis: FakeRedis, store: LocalArtifactStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_pipeline(monkeypatch, fail_after_partial=True)
    upload = _upload(store)
    service = _service(redis, store, is_async=False)
    service.submit(JOB)
    view = service.get(JOB)
    assert view is not None
    assert view.status is JobStatus.FAILED
    assert view.artifacts == ()
    assert view.error is not None
    assert "RuntimeError" in view.error
    assert "boom" in view.error
    assert "second line" not in view.error
    assert "Traceback" not in view.error
    assert store.artifact(JOB, ArtifactName.ANNOTATED) is None
    assert [p.name for p in store.job_dir(JOB).iterdir()] == [upload.name]


def test_run_analysis_reraises(store: LocalArtifactStore, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_pipeline(monkeypatch, fail_after_partial=True)
    _upload(store)
    with pytest.raises(RuntimeError, match="boom"):
        jobs.run_analysis(JOB)
    assert store.artifact(JOB, ArtifactName.ANNOTATED) is None


def test_failure_while_building_components_cleans_and_reraises(
    store: LocalArtifactStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(_: Settings) -> Any:
        raise OSError("no weights")

    monkeypatch.setattr(jobs, "build_components", broken)
    _upload(store)
    with pytest.raises(OSError, match="no weights"):
        jobs.run_analysis(JOB)


@pytest.mark.parametrize(
    ("rq_status", "expected"),
    [
        (RqStatus.QUEUED, JobStatus.QUEUED),
        (RqStatus.DEFERRED, JobStatus.QUEUED),
        (RqStatus.SCHEDULED, JobStatus.QUEUED),
        (RqStatus.STARTED, JobStatus.RUNNING),
        (RqStatus.FINISHED, JobStatus.SUCCEEDED),
        (RqStatus.FAILED, JobStatus.FAILED),
        (RqStatus.STOPPED, JobStatus.CANCELLED),
        (RqStatus.CANCELED, JobStatus.CANCELLED),
    ],
)
def test_status_mapping_from_rq(
    redis: FakeRedis, store: LocalArtifactStore, rq_status: RqStatus, expected: JobStatus
) -> None:
    service = _service(redis, store, is_async=True)
    service.submit(JOB)
    Job.fetch(JOB, connection=redis).set_status(rq_status)
    view = service.get(JOB)
    assert view is not None
    assert view.status is expected
    assert view.artifacts == ()
    assert (view.error is not None) is (expected is JobStatus.FAILED)


def test_unmapped_rq_status_raises(redis: FakeRedis, store: LocalArtifactStore) -> None:
    service = _service(redis, store, is_async=True)
    service.submit(JOB)
    Job.fetch(JOB, connection=redis).set_status(RqStatus.CREATED)
    with pytest.raises(ValueError, match="unexpected RQ status"):
        service.get(JOB)


def test_cancel_running_job_sends_stop_and_deletes(
    redis: FakeRedis, store: LocalArtifactStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    _upload(store)
    service = _service(redis, store, is_async=True)
    service.submit(JOB)
    Job.fetch(JOB, connection=redis).set_status(RqStatus.STARTED)
    stopped: list[str] = []
    monkeypatch.setattr(jobs, "send_stop_job_command", lambda _conn, job_id: stopped.append(job_id))
    assert service.cancel_or_delete(JOB) is True
    assert stopped == [JOB]
    assert service.get(JOB) is None
    assert not store.job_dir(JOB).exists()


def test_delete_running_job_leaves_no_key_without_expiry(
    redis: FakeRedis, store: LocalArtifactStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stop is asynchronous: the worker writes to the job after the API answered."""
    _upload(store)
    cfg = QueueConfig(job_ttl_s=456)
    service = JobService(Queue(connection=redis, is_async=True), store, cfg)
    service.submit(JOB)
    worker_side = Job.fetch(JOB, connection=redis)
    worker_side.set_status(RqStatus.STARTED)
    redis.persist(Job.key_for(JOB))  # rq persists the key when a worker starts the job
    monkeypatch.setattr(jobs, "send_stop_job_command", lambda _conn, _job_id: None)
    assert service.cancel_or_delete(JOB) is True
    worker_side.meta["progress"] = 0.5
    worker_side.save_meta()  # a progress write still in flight
    worker_side.set_status(RqStatus.STOPPED)  # the worker's stop handling
    assert 0 < redis.ttl(Job.key_for(JOB)) <= cfg.job_ttl_s
    assert service.get(JOB) is None
    assert service.cancel_or_delete(JOB) is False
    assert not store.job_dir(JOB).exists()


def test_cancel_running_job_not_yet_assigned_to_worker(
    redis: FakeRedis, store: LocalArtifactStore
) -> None:
    service = _service(redis, store, is_async=True)
    service.submit(JOB)
    Job.fetch(JOB, connection=redis).set_status(RqStatus.STARTED)  # no worker_name
    assert service.cancel_or_delete(JOB) is True
    assert service.get(JOB) is None


def test_delete_finished_job(
    redis: FakeRedis, store: LocalArtifactStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_pipeline(monkeypatch)
    _upload(store)
    service = _service(redis, store, is_async=False)
    service.submit(JOB)
    assert service.cancel_or_delete(JOB) is True
    assert service.get(JOB) is None
    assert not store.job_dir(JOB).exists()


def test_delete_when_only_store_dir_remains(redis: FakeRedis, store: LocalArtifactStore) -> None:
    _upload(store)
    service = _service(redis, store, is_async=True)
    assert service.cancel_or_delete(JOB) is True
    assert not store.job_dir(JOB).exists()


def _vanish(monkeypatch: pytest.MonkeyPatch) -> None:
    def gone(self: Job, refresh: bool = True) -> RqStatus:
        raise InvalidJobOperation("job vanished")

    monkeypatch.setattr(Job, "get_status", gone)


def test_get_job_vanishing_mid_call_is_none(
    redis: FakeRedis, store: LocalArtifactStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _service(redis, store, is_async=True)
    service.submit(JOB)
    _vanish(monkeypatch)
    assert service.get(JOB) is None


def test_cancel_job_vanishing_mid_call_still_cleans_store(
    redis: FakeRedis, store: LocalArtifactStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _service(redis, store, is_async=True)
    _upload(store)
    service.submit(JOB)
    _vanish(monkeypatch)
    assert service.cancel_or_delete(JOB) is True
    assert not store.job_dir(JOB).exists()


@pytest.fixture
def torch_threads(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """A fake torch module, recording the thread counts it is given."""
    counts: list[int] = []
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=counts.append))
    return counts


def test_preload_limits_torch_to_one_thread_before_loading_the_models(
    torch_threads: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    at_build: list[int] = []

    def build(_: Settings) -> Any:
        at_build.extend(torch_threads)
        return _FakeComponents()

    monkeypatch.setattr(jobs, "build_components", build)
    jobs.preload_components()
    assert at_build == [1]


def test_run_analysis_without_preload_keeps_the_torch_threads(
    torch_threads: list[int], store: LocalArtifactStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_pipeline(monkeypatch)
    _upload(store)
    jobs.run_analysis(JOB)
    assert torch_threads == []


@pytest.mark.usefixtures("torch_threads")
def test_preload_components_builds_once_and_run_analysis_reuses_them(
    runtime_calls: dict[str, int],
) -> None:
    jobs.preload_components()
    jobs.preload_components()
    assert runtime_calls == {"load": 1, "build": 1}


def test_error_fallback_from_rq_result_hides_storage_paths(
    redis: FakeRedis, store: LocalArtifactStore, settings: Settings
) -> None:
    """Failures that bypass run_analysis (e.g. a timeout) only leave RQ's `exc_string`."""
    service = _service(redis, store, is_async=True)
    service.submit(JOB)
    job = Job.fetch(JOB, connection=redis)
    upload = store.job_dir(JOB) / "upload"
    trace = (
        "Traceback (most recent call last):\n"
        f'  File "{store.job_dir(JOB)}/x.py", line 1\n'
        f"OSError: cannot read {upload} under {settings.storage.root}\n"
    )
    Result.create_failure(job, QueueConfig().job_ttl_s, exc_string=trace)
    job.set_status(RqStatus.FAILED)
    view = service.get(JOB)
    assert view is not None
    assert view.error == "OSError: cannot read upload under storage"
    assert str(settings.storage.root) not in view.error


def test_error_from_job_meta_hides_storage_paths(
    redis: FakeRedis, store: LocalArtifactStore, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unreadable(video: Path, out_dir: Path, *args: object, **kwargs: object) -> None:
        raise OSError(f"cannot write {out_dir / ArtifactName.STATS.value} from {video}")

    monkeypatch.setattr(jobs, "analyze_clip", unreadable)
    _upload(store)
    service = _service(redis, store, is_async=False)
    service.submit(JOB)
    view = service.get(JOB)
    assert view is not None
    assert view.error == f"OSError: cannot write job/{ArtifactName.STATS.value} from upload"
    assert str(settings.storage.root) not in view.error
