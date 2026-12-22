"""End-to-end tests of the running docker compose stack: `make e2e`.

The stack is already up. The tests share it and only change the number of workers.
"""

import json
import subprocess
import time
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx2
import pytest

from futbol_eye.config import ModelsConfig
from futbol_eye.domain.artifacts import ArtifactName
from futbol_eye.domain.types import HomographyStatus, Role
from futbol_eye.render.schemas import RadarDoc, StatsDoc

pytestmark = pytest.mark.e2e

BASE_URL = "http://127.0.0.1:8000"
CLIP = Path(__file__).parents[1] / "fixtures" / "e2e_clip.mp4"
CLIP_FRAMES = 75
CLIP_FPS = 25.0
CLIP_SIZE = (1280, 720)
# About 17 outfield players are in view for the whole clip. Ten tracks seen for at least 1 s
# (see compose.yml) leaves room for misses. It is a floor against gross failures only: a tracker
# that splits players into several long tracks could still reach it.
MIN_PLAYER_TRACKS = 10

POLL_S = 1.0
WORKERS_READY_S = 300.0  # includes the model download when the cache is cold
JOB_TIMEOUT_S = 420.0
# No progress for this long is a hang. The silent steps are loading the models, about 8 s at the
# start of every job, and the team fit, which is the longest.
STALL_S = 150.0
STOP_TIMEOUT_S = 30.0
COMMAND_TIMEOUT_S = 120.0

Job = dict[str, Any]


def _run(*args: str, stdin: bytes | None = None) -> str:
    result = subprocess.run(
        args, input=stdin, capture_output=True, timeout=COMMAND_TIMEOUT_S, check=False
    )
    assert result.returncode == 0, f"{args} failed: {result.stderr.decode()}"
    return result.stdout.decode().strip()


def _compose(*args: str, stdin: bytes | None = None) -> str:
    return _run("docker", "compose", *args, stdin=stdin)


def _redis(*args: str) -> str:
    return _compose("exec", "-T", "redis", "redis-cli", *args)


def _wait_until(condition: Callable[[], bool], timeout_s: float, what: str) -> None:
    deadline = time.monotonic() + timeout_s
    while not condition():
        if time.monotonic() > deadline:
            pytest.fail(f"timed out after {timeout_s:.0f} s waiting for {what}")
        time.sleep(POLL_S)


def _workers() -> list[str]:
    """Identity of each running worker container; a restart changes it."""
    ids = _compose("ps", "--quiet", "--status", "running", "worker").split()
    return sorted(_run("docker", "inspect", "-f", "{{.Id}} {{.State.StartedAt}}", i) for i in ids)


def _scale_workers(n: int) -> list[str]:
    """Run exactly `n` workers and wait until each has its weights and listens."""
    _compose("up", "--detach", "--no-recreate", "--no-deps", "--scale", f"worker={n}", "worker")

    def ready() -> bool:
        running = len(_workers())
        assert running == n, f"{running} of {n} workers are running: did one exit while starting?"
        return _redis("SCARD", "rq:workers") == str(n)

    _wait_until(ready, WORKERS_READY_S, f"{n} workers to listen")
    return _workers()


@pytest.fixture(scope="module")
def client() -> Iterator[httpx2.Client]:
    with httpx2.Client(base_url=BASE_URL, timeout=30.0) as c:
        yield c


def _submit(client: httpx2.Client) -> str:
    """Upload the clip and return the status URL of the new job."""
    response = client.post("/v1/jobs", files={"file": (CLIP.name, CLIP.read_bytes(), "video/mp4")})
    assert response.status_code == 202, response.text
    return str(response.json()["status_url"])


def _get(client: httpx2.Client, url: str) -> Job:
    response = client.get(url)
    assert response.status_code == 200, response.text
    job: Job = response.json()
    assert job["status"] in {"queued", "running", "succeeded"}, job
    return job


class _Watch:
    """Polls jobs, failing when one fails, stalls or takes too long."""

    def __init__(self, client: httpx2.Client, *urls: str) -> None:
        self._client = client
        self._urls = urls
        self._start = self._changed = time.monotonic()
        self._last: list[Job] = []

    def poll(self) -> list[Job]:
        jobs = [_get(self._client, url) for url in self._urls]
        now = time.monotonic()
        if jobs != self._last:
            self._last, self._changed = jobs, now
        if now - self._changed > STALL_S:
            pytest.fail(f"no progress for {STALL_S:.0f} s, the worker hangs: {jobs}")
        if now - self._start > JOB_TIMEOUT_S:
            pytest.fail(f"not finished after {JOB_TIMEOUT_S:.0f} s: {jobs}")
        return jobs

    def until(self, condition: Callable[[Job], bool]) -> list[Job]:
        """Poll until every job meets `condition`."""
        jobs = self.poll()
        while not all(map(condition, jobs)):
            time.sleep(POLL_S)
            jobs = self.poll()
        return jobs


def _succeeded(job: Job) -> bool:
    return bool(job["status"] == "succeeded")


def _is_analysing(job: Job) -> bool:
    """Running with progress reported, so the job's own process is past its first inference."""
    return bool(job["status"] == "running" and job["progress"] > 0)


@dataclass(frozen=True)
class _Run:
    job: Job
    workers: list[str]


@pytest.fixture(scope="module")
def first_run(client: httpx2.Client) -> _Run:
    """The first job of a single worker, finished."""
    workers = _scale_workers(1)
    (job,) = _Watch(client, _submit(client)).until(_succeeded)
    return _Run(job, workers)


def _ffprobe(video: bytes) -> dict[str, Any]:
    """Probe with the image's own ffprobe, so that the host needs no ffmpeg."""
    entries = "stream=codec_name,width,height,avg_frame_rate,nb_read_frames"
    args = ("-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries", entries)
    out = _compose(
        "exec", "-T", "api", "ffprobe", *args, "-of", "json", "-i", "pipe:0", stdin=video
    )
    (stream,) = json.loads(out)["streams"]
    return dict(stream)


def _report(radar: RadarDoc, stats: StatsDoc) -> None:
    """Print how the pinned weights did on this footage. Information, not a gate."""
    n = len(radar.frames)
    statuses = Counter(frame.status for frame in radar.frames)
    with_homography = n - statuses[HomographyStatus.LOST]
    print("\n--- fixture clip results ---")
    print(
        f"tracks by role: { {str(k): v for k, v in Counter(t.role for t in stats.tracks).items()} }"
    )
    print(f"tracks by team: {dict(Counter(t.team for t in stats.tracks))}")
    print(f"frames with a homography: {with_homography}/{n} = {with_homography / n:.0%}")
    print(f"homography status: { {str(k): v for k, v in statuses.items()} }")
    print(f"radar players per frame: {sum(len(f.players) for f in radar.frames) / n:.1f}")
    print(f"frames with the ball on the radar: {sum(f.ball is not None for f in radar.frames)}/{n}")
    print(f"possession: {stats.possession}")
    print(f"processing time: {stats.processing_seconds:.1f} s")


def test_upload_that_is_not_a_video_is_rejected(client: httpx2.Client) -> None:
    response = client.post("/v1/jobs", files={"file": ("a.mp4", b"not a video" * 100, "video/mp4")})
    assert response.status_code == 422
    assert response.headers["content-type"].startswith("application/problem+json")
    problem = response.json()
    assert problem["status"] == 422
    assert problem["title"] == "Invalid video"
    assert "/" not in problem["detail"]
    assert "/data" not in response.text


def test_submit_clip_and_get_artifacts(client: httpx2.Client, first_run: _Run) -> None:
    job = first_run.job
    assert job["progress"] == 100
    assert set(job["artifacts"]) == {name.value for name in ArtifactName}
    files: dict[str, bytes] = {}
    for name, url in job["artifacts"].items():
        response = client.get(url)
        assert response.status_code == 200, name
        files[name] = response.content

    radar = RadarDoc.model_validate_json(files[ArtifactName.RADAR])
    stats = StatsDoc.model_validate_json(files[ArtifactName.STATS])
    _report(radar, stats)

    assert radar.fps == pytest.approx(CLIP_FPS)
    assert len(radar.frames) == CLIP_FRAMES
    assert stats.clip.fps == pytest.approx(CLIP_FPS)
    assert (stats.clip.width, stats.clip.height) == CLIP_SIZE
    models = ModelsConfig()
    assert stats.models.detector == f"{models.detector_repo}@{models.detector_revision}"
    assert stats.models.pitch == f"{models.pitch_repo}@{models.pitch_revision}"

    players = {t.track_id: t.team for t in stats.tracks if t.role is Role.PLAYER}
    assert len(players) >= MIN_PLAYER_TRACKS
    assert set(players.values()) == {0, 1}

    video = _ffprobe(files[ArtifactName.ANNOTATED])
    assert video["codec_name"] == "h264"
    assert (video["width"], video["height"]) == CLIP_SIZE
    assert video["avg_frame_rate"] == "25/1"
    assert int(video["nb_read_frames"]) == CLIP_FRAMES
    assert files[ArtifactName.HEATMAP].startswith(b"\x89PNG\r\n\x1a\n")


def test_compiled_code_is_cached_on_the_shared_volume(first_run: _Run) -> None:
    """Otherwise the first job of every new worker container compiles UMAP's code again."""
    cached = _compose("exec", "-T", "worker", "find", "/models/numba", "-name", "*.nbc")
    assert cached


def test_worker_takes_the_next_job_after_a_running_one_is_deleted(
    client: httpx2.Client, first_run: _Run
) -> None:
    """Also the sequential case: the worker of `first_run` runs a second and a third job."""
    assert _scale_workers(1) == first_run.workers
    deleted = _submit(client)
    _Watch(client, deleted).until(_is_analysing)

    assert client.delete(deleted).status_code == 204
    assert client.get(deleted).status_code == 404
    assert client.delete(deleted).status_code == 404
    following = _submit(client)

    # The API hides a deleted job at once, so only RQ's own state shows that the work stopped.
    key = f"rq:job:{deleted.rsplit('/', 1)[-1]}"
    _wait_until(
        lambda: _redis("HGET", key, "status") == "stopped", STOP_TIMEOUT_S, "the job to be stopped"
    )
    _Watch(client, following).until(_succeeded)
    assert client.get(deleted).status_code == 404
    assert _workers() == first_run.workers, "the worker was restarted or replaced"


def test_scaled_workers_process_concurrently(client: httpx2.Client) -> None:
    _scale_workers(2)
    first, second = _submit(client), _submit(client)
    watch = _Watch(client, first, second)
    overlapped = False
    while True:
        jobs = watch.poll()
        # The first job is read again after the second: running before and after that moment, it
        # was running at that moment too.
        if not overlapped and all(map(_is_analysing, jobs)):
            overlapped = _is_analysing(_get(client, first))
        if all(map(_succeeded, jobs)):
            break
        time.sleep(POLL_S)
    assert overlapped, "the two jobs never ran at the same time"
