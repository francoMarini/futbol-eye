"""Request and response models of the v1 API."""

from __future__ import annotations

from pydantic import BaseModel, Field

from futbol_eye.worker.jobs import JobStatus


class JobCreated(BaseModel):
    job_id: str = Field(description="Identifier of the new job (32 lowercase hex characters).")
    status_url: str = Field(description="URL of `GET /v1/jobs/{job_id}` for this job.")


class JobStatusResponse(BaseModel):
    job_id: str
    status: JobStatus = Field(
        description=(
            "Job state: `queued`, `running`, `succeeded` or `failed`. `cancelled` is reached "
            "only by a job stopped outside the API (for example with RQ's own tools): "
            "`DELETE` removes the job, which then answers 404."
        )
    )
    progress: float = Field(
        ge=0, le=100, description="Progress as a percentage from 0 to 100 (100 once succeeded)."
    )
    error: str | None = Field(description="Short failure reason; only when status is `failed`.")
    artifacts: dict[str, str] = Field(
        description=(
            "Artifact name to download URL, for the files this job has; empty until status is "
            "`succeeded`. `radar.json` and `heatmap.png` exist only when the job ran the pitch "
            "model. `team_colors` in `stats.json` has the colours of team 0 and team 1 in the "
            "annotated video, as `#rrggbb`."
        )
    )


class Health(BaseModel):
    status: str


class Problem(BaseModel):
    """RFC 9457 problem details (`application/problem+json`)."""

    type: str = "about:blank"
    title: str
    status: int
    detail: str
