"""RQ job service: enqueue analyses, report their state, cancel or delete them.

`run_analysis` is the function the worker executes. It reads the upload from the artifact
store, runs the pipeline into the job directory and reports progress through `job.meta`.
Failures surface through RQ (status `failed`); the partial artifacts are removed first.
"""

from __future__ import annotations

import contextlib
import shutil
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import structlog
from redis import Redis
from rq import Queue, get_current_job
from rq.command import send_stop_job_command
from rq.exceptions import InvalidJobOperation, NoSuchJobError
from rq.job import Job
from rq.job import JobStatus as RqStatus

from futbol_eye.components import build_components, limit_torch_threads
from futbol_eye.config import QueueConfig, Settings, load_settings
from futbol_eye.domain.artifacts import ArtifactName
from futbol_eye.pipeline.run import analyze_clip
from futbol_eye.pipeline.types import PipelineComponents
from futbol_eye.worker.store import UPLOAD_NAME, ArtifactStore, LocalArtifactStore

_log = structlog.get_logger(__name__)

_PROGRESS_KEY = "progress"
# Hash field marking a running job the API deleted; the job then only waits to expire.
_DELETED_FIELD = "futbol_eye_deleted"
_ERROR_KEY = "error"
_DONE = 1.0
_GENERIC_ERROR = "job failed"
_MAX_ERROR_CHARS = 300
# Client-facing names that replace server paths in job errors.
_JOB_DIR_ALIAS = "job"
_STORAGE_ALIAS = "storage"


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class JobView:
    """What the API reports about a job."""

    id: str
    status: JobStatus
    progress: float
    error: str | None
    artifacts: tuple[ArtifactName, ...]


_STATUS_MAP: dict[RqStatus, JobStatus] = {
    RqStatus.QUEUED: JobStatus.QUEUED,
    RqStatus.DEFERRED: JobStatus.QUEUED,
    RqStatus.SCHEDULED: JobStatus.QUEUED,
    RqStatus.STARTED: JobStatus.RUNNING,
    RqStatus.FINISHED: JobStatus.SUCCEEDED,
    RqStatus.FAILED: JobStatus.FAILED,
    RqStatus.STOPPED: JobStatus.CANCELLED,
    RqStatus.CANCELED: JobStatus.CANCELLED,
}


def _map_status(status: RqStatus) -> JobStatus:
    try:
        return _STATUS_MAP[status]
    except KeyError:
        raise ValueError(f"unexpected RQ status {status.value!r}") from None


def _redact(text: str, job_dir: Path) -> str:
    """Replace the upload path, the job directory and the storage root with neutral names.

    Both the configured and the resolved form of each path are replaced, longest first, so
    client-facing errors never reveal where the service keeps its files.
    """
    aliases = (
        (job_dir / UPLOAD_NAME, UPLOAD_NAME),
        (job_dir, _JOB_DIR_ALIAS),
        (job_dir.parent, _STORAGE_ALIAS),
    )
    for path, alias in aliases:
        for form in sorted({str(path.resolve()), str(path)}, key=len, reverse=True):
            text = text.replace(form, alias)
    return text


def _error_message(job: Job, job_dir: Path) -> str:
    """Short and safe: `Type: first line`, never a traceback nor a server path."""
    message = job.meta.get(_ERROR_KEY)
    if isinstance(message, str) and message:
        return _redact(message, job_dir)
    result = job.latest_result()  # failures that bypass run_analysis, e.g. a timeout
    trace = _redact((result.exc_string or "") if result is not None else "", job_dir)
    lines = [line for line in trace.strip().splitlines() if line.strip()]
    return lines[-1][:_MAX_ERROR_CHARS] if lines else _GENERIC_ERROR


class JobService:
    """Submit, inspect and remove analysis jobs on an RQ queue."""

    def __init__(self, queue: Queue, store: ArtifactStore, cfg: QueueConfig) -> None:
        self._queue = queue
        self._store = store
        self._cfg = cfg

    @property
    def _connection(self) -> Redis:
        return self._queue.connection

    def submit(self, job_id: str) -> None:
        """Enqueue the analysis of the upload already stored for `job_id`."""
        self._store.job_dir(job_id)  # validates the id
        self._queue.enqueue(
            "futbol_eye.worker.jobs.run_analysis",
            job_id,
            job_id=job_id,
            job_timeout=self._cfg.job_timeout_s,
            ttl=self._cfg.job_ttl_s,  # a job still queued expires in step with the purge
            result_ttl=self._cfg.job_ttl_s,
            failure_ttl=self._cfg.job_ttl_s,
        )

    def _fetch(self, job_id: str) -> Job | None:
        self._store.job_dir(job_id)  # validates the id
        if self._connection.hexists(Job.key_for(job_id), _DELETED_FIELD):
            return None
        try:
            return Job.fetch(job_id, connection=self._connection)
        except NoSuchJobError:
            return None

    def get(self, job_id: str) -> JobView | None:
        job = self._fetch(job_id)
        if job is None:
            return None
        try:
            status = _map_status(job.get_status())
        except InvalidJobOperation:  # the job expired or was deleted since the fetch
            return None
        progress = float(job.meta.get(_PROGRESS_KEY, 0.0))
        if status is JobStatus.SUCCEEDED:
            progress = _DONE
        artifacts: tuple[ArtifactName, ...] = ()
        if status is JobStatus.SUCCEEDED:
            artifacts = tuple(n for n in ArtifactName if self._store.artifact(job_id, n))
        error = (
            _error_message(job, self._store.job_dir(job_id)) if status is JobStatus.FAILED else None
        )
        return JobView(job_id, status, progress, error, artifacts)

    def cancel_or_delete(self, job_id: str) -> bool:
        """Stop the job if it is pending or running, and remove everything kept for it.

        Returns False when neither the queue nor the store knows the job. A running job is
        not deleted from Redis but retired (see `_retire`); it reads as unknown from then on.
        """
        job = self._fetch(job_id)
        known = job is not None or self._store.job_dir(job_id).exists()
        if job is not None:
            self._drop(job)
        self._store.delete(job_id)
        return known

    def _drop(self, job: Job) -> None:
        try:
            status = job.get_status()
        except InvalidJobOperation:  # already gone: nothing left to stop
            return
        if status is RqStatus.STARTED:
            # InvalidJobOperation: not attached to a worker yet; retiring the job is enough.
            with contextlib.suppress(InvalidJobOperation):
                send_stop_job_command(self._connection, job.id)
            self._retire(job)
            return
        if status in (RqStatus.QUEUED, RqStatus.DEFERRED, RqStatus.SCHEDULED):
            job.cancel()
        job.delete()

    def _retire(self, job: Job) -> None:
        """Hide a running job and let its hash expire instead of deleting it.

        The stop is asynchronous: the worker still writes progress and then the stopped
        status to the job hash after this call. Had the hash been deleted, those writes would
        recreate it without an expiry. Kept with a TTL, later writes leave the TTL in place
        (RQ's failure handling sets `failure_ttl` again), so no key outlives `job_ttl_s`.
        """
        with self._connection.pipeline() as pipe:
            pipe.hset(job.key, _DELETED_FIELD, 1)
            pipe.expire(job.key, self._cfg.job_ttl_s)
            pipe.execute()


_settings: Settings | None = None
_components: PipelineComponents | None = None


def _get_settings() -> Settings:
    """Settings, loaded once per worker process."""
    global _settings  # noqa: PLW0603 - per-process cache
    if _settings is None:
        _settings = load_settings()
    return _settings


def _get_components(settings: Settings) -> PipelineComponents:
    """Heavy components, built once per worker process from the same settings."""
    global _components  # noqa: PLW0603 - per-process cache of the loaded models
    if _components is None:
        _components = build_components(settings)
    return _components


def preload_components() -> None:
    """Load the settings and the models now, so the first job does not pay for it.

    For the worker process only, which RQ forks for each job: torch must be limited to one
    thread before any model is loaded, or inference hangs in the job process.
    """
    settings = _get_settings()
    limit_torch_threads()
    _get_components(settings)


class _ProgressWriter:
    """Writes progress to `job.meta` only when it advanced by `step`; 1.0 is always written."""

    def __init__(self, job: Job | None, step: float) -> None:
        self._job = job
        self._step = step
        self._written = 0.0

    def __call__(self, value: float) -> None:
        if self._job is None or value <= self._written:
            return
        if value < _DONE and value - self._written < self._step:
            return
        self._written = value
        self._job.meta[_PROGRESS_KEY] = value
        self._job.save_meta()  # type: ignore[no-untyped-call]  # rq 3 omits the annotation


def _remove_outputs(store: ArtifactStore, job_id: str) -> None:
    """Delete everything in the job directory except the upload."""
    job_dir = store.job_dir(job_id)
    if not job_dir.is_dir():
        return
    for entry in job_dir.iterdir():
        if entry.name == UPLOAD_NAME:
            continue
        if entry.is_dir() and not entry.is_symlink():
            shutil.rmtree(entry, ignore_errors=True)
        else:
            entry.unlink(missing_ok=True)


def _short_error(exc: BaseException, job_dir: Path) -> str:
    """`Type: first line` of `exc` with server paths redacted (before truncation)."""
    first = (_redact(str(exc), job_dir).splitlines() or [""])[0]
    return f"{type(exc).__name__}: {first}"[:_MAX_ERROR_CHARS]


def run_analysis(job_id: str) -> None:
    """Worker entry point: analyse the stored upload of `job_id`.

    On any exception the partial artifacts are removed (the upload is kept, as the job TTL
    purge removes the whole directory) and the exception is re-raised so RQ marks the job
    failed.
    """
    job = get_current_job()
    settings = _get_settings()
    store = LocalArtifactStore(settings.storage.root)
    try:
        components = _get_components(settings)
        writer = _ProgressWriter(job, settings.queue.progress_step)
        analyze_clip(
            store.upload_path(job_id),
            store.job_dir(job_id),
            components,
            settings.pipeline,
            progress=writer,
        )
        writer(_DONE)
    except Exception as exc:
        _log.error("job_failed", job_id=job_id, error=str(exc))  # server-side: paths kept
        _remove_outputs(store, job_id)
        if job is not None:
            job.meta[_ERROR_KEY] = _short_error(exc, store.job_dir(job_id))
            job.save_meta()  # type: ignore[no-untyped-call]
        raise
