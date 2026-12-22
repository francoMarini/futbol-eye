"""FastAPI application: the v1 jobs API and the health probes."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from futbol_eye.api.errors import register_error_handlers
from futbol_eye.api.purge import purge_lifespan
from futbol_eye.api.schemas import Health, JobCreated, JobStatusResponse, Problem
from futbol_eye.api.uploads import FILE_FIELD, MULTIPART_MEDIA_TYPE, receive_upload
from futbol_eye.api.validation import BYTES_PER_MIB, validate_video
from futbol_eye.config import Settings
from futbol_eye.worker.jobs import JobService, JobStatus
from futbol_eye.worker.store import ArtifactName, ArtifactStore

API_PREFIX = "/v1"
JOB_NOT_FOUND = "Job not found."
ARTIFACT_NOT_FOUND = "Artifact not found."
NOT_READY = "The service cannot reach its queue."

_MEDIA_TYPES: dict[ArtifactName, str] = {
    ArtifactName.ANNOTATED: "video/mp4",
    ArtifactName.RADAR: "application/json",
    ArtifactName.STATS: "application/json",
    ArtifactName.HEATMAP: "image/png",
}
_PERCENT = 100.0

_UPLOAD_BODY: dict[str, Any] = {
    "requestBody": {
        "required": True,
        "content": {
            MULTIPART_MEDIA_TYPE: {
                "schema": {
                    "type": "object",
                    "required": [FILE_FIELD],
                    "properties": {FILE_FIELD: {"type": "string", "format": "binary"}},
                }
            }
        },
    }
}

_PROBLEM_RESPONSES: dict[int | str, dict[str, Any]] = {
    status: {
        "model": Problem,
        "description": "Problem details (RFC 9457).",
        "content": {"application/problem+json": {}},
    }
    for status in (404, 413, 415, 422)
}


def create_app(
    settings: Settings,
    jobs: JobService,
    store: ArtifactStore,
    redis_ping: Callable[[], bool],
) -> FastAPI:
    """Build the API around an already wired job service and artifact store."""
    app = FastAPI(
        lifespan=purge_lifespan(store, settings.queue),
        title="FutbolEye API",
        summary="Analyse short football clips: annotated video, radar and statistics.",
    )
    register_error_handlers(app)
    router = APIRouter(prefix=API_PREFIX)

    def valid_job_id(job_id: str) -> str:
        try:
            store.job_dir(job_id)  # validates the id and nothing else
        except ValueError:
            raise HTTPException(404, JOB_NOT_FOUND) from None
        return job_id

    @router.post(
        "/jobs",
        status_code=202,
        response_model=JobCreated,
        openapi_extra=_UPLOAD_BODY,
        responses={k: _PROBLEM_RESPONSES[k] for k in (413, 415, 422)},
        summary="Upload a clip and queue its analysis",
    )
    async def create_job(request: Request) -> JobCreated:
        job_id = uuid4().hex
        limit_bytes = settings.api.max_upload_mb * BYTES_PER_MIB
        dest = store.upload_path(job_id)
        try:
            upload = await receive_upload(request, dest, limit_bytes)
            await run_in_threadpool(
                validate_video,
                dest,
                upload.content_type,
                upload.size_bytes,
                settings.api,
                settings.video,
            )
            await run_in_threadpool(jobs.submit, job_id)
        except BaseException:
            store.delete(job_id)
            raise
        return JobCreated(
            job_id=job_id,
            status_url=str(request.url_for("get_job", job_id=job_id)),
        )

    @router.get(
        "/jobs/{job_id}",
        response_model=JobStatusResponse,
        responses={404: _PROBLEM_RESPONSES[404]},
        summary="Status, progress and artifact links of a job",
    )
    def get_job(request: Request, job_id: str = Depends(valid_job_id)) -> JobStatusResponse:
        view = jobs.get(job_id)
        if view is None:
            raise HTTPException(404, JOB_NOT_FOUND)
        links = {
            name.value: str(request.url_for("get_artifact", job_id=job_id, name=name.value))
            for name in view.artifacts
        }
        return JobStatusResponse(
            job_id=view.id,
            status=view.status,
            progress=round(view.progress * _PERCENT, 1),
            error=view.error,
            artifacts=links,
        )

    @router.get(
        "/jobs/{job_id}/artifacts/{name}",
        response_class=FileResponse,
        responses={404: _PROBLEM_RESPONSES[404]},
        summary="Download one artifact of a succeeded job",
    )
    def get_artifact(name: str, job_id: str = Depends(valid_job_id)) -> FileResponse:
        try:
            artifact = ArtifactName(name)  # allow-list: the input never becomes a path
        except ValueError:
            raise HTTPException(404, ARTIFACT_NOT_FOUND) from None
        view = jobs.get(job_id)
        if view is None:
            raise HTTPException(404, JOB_NOT_FOUND)
        path: Path | None = (
            store.artifact(job_id, artifact) if view.status is JobStatus.SUCCEEDED else None
        )
        if path is None:
            raise HTTPException(404, ARTIFACT_NOT_FOUND)
        return FileResponse(path, media_type=_MEDIA_TYPES[artifact], filename=artifact.value)

    @router.delete(
        "/jobs/{job_id}",
        status_code=204,
        responses={404: _PROBLEM_RESPONSES[404]},
        summary="Cancel a job and delete everything kept for it",
    )
    def delete_job(job_id: str = Depends(valid_job_id)) -> Response:
        if not jobs.cancel_or_delete(job_id):
            raise HTTPException(404, JOB_NOT_FOUND)
        return Response(status_code=204)

    app.include_router(router)

    @app.get("/healthz", response_model=Health, summary="Liveness")
    def healthz() -> Health:
        return Health(status="ok")

    @app.get(
        "/readyz",
        response_model=Health,
        responses={503: {"model": Problem, "content": {"application/problem+json": {}}}},
        summary="Readiness, including Redis",
    )
    def readyz() -> Health:
        try:
            ready = redis_ping()
        except Exception:
            ready = False
        if not ready:
            raise HTTPException(503, NOT_READY)
        return Health(status="ready")

    return app
