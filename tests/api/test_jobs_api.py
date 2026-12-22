from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from rq.job import Job
from tests.api.support import Env, EnvFactory

from futbol_eye.api import app as app_module
from futbol_eye.api import validation
from futbol_eye.api.validation import BYTES_PER_MIB
from futbol_eye.config import ApiConfig
from futbol_eye.domain.artifacts import ArtifactName
from futbol_eye.io.frame_rate import VariableFrameRateError, check_constant_frame_rate
from futbol_eye.worker import jobs

PROBLEM = "application/problem+json"
UNKNOWN = "f" * 32


def _post(env: Env, data: bytes, content_type: str = "video/mp4", field: str = "file"):  # type: ignore[no-untyped-def]
    return env.client.post("/v1/jobs", files={field: ("clip.mp4", data, content_type)})


def _assert_problem(response, status: int) -> dict[str, object]:  # type: ignore[no-untyped-def]
    assert response.status_code == status
    assert response.headers["content-type"] == PROBLEM
    body = response.json()
    assert body["status"] == status
    assert body["type"] == "about:blank"
    assert body["title"]
    assert body["detail"]
    return body  # type: ignore[no-any-return]


def test_post_returns_202_and_status_url(env: Env, video_bytes: bytes) -> None:
    response = _post(env, video_bytes)
    assert response.status_code == 202
    body = response.json()
    assert set(body) == {"job_id", "status_url"}
    assert len(body["job_id"]) == 32
    assert body["status_url"].endswith(f"/v1/jobs/{body['job_id']}")
    assert env.client.get(body["status_url"]).status_code == 200


def test_full_lifecycle_to_succeeded(env: Env, video_bytes: bytes) -> None:
    job_id = _post(env, video_bytes).json()["job_id"]
    body = env.client.get(f"/v1/jobs/{job_id}").json()
    assert body["status"] == "succeeded"
    assert body["progress"] == 100.0
    assert body["error"] is None
    assert set(body["artifacts"]) == {n.value for n in ArtifactName}
    for name, url in body["artifacts"].items():
        assert url.endswith(f"/v1/jobs/{job_id}/artifacts/{name}")
        assert env.client.get(url).status_code == 200


def test_job_without_pitch_model_lists_two_artifacts(
    env: Env, video_bytes: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    def without_pitch(video: Path, out_dir: Path, *args: object, **kwargs: object) -> None:
        for name in (ArtifactName.ANNOTATED, ArtifactName.STATS):
            (out_dir / name.value).write_bytes(b"x")

    monkeypatch.setattr(jobs, "analyze_clip", without_pitch)
    url = f"/v1/jobs/{_post(env, video_bytes).json()['job_id']}"
    body = env.client.get(url).json()
    assert body["status"] == "succeeded"
    assert set(body["artifacts"]) == {"annotated.mp4", "stats.json"}
    for name in ("radar.json", "heatmap.png"):
        _assert_problem(env.client.get(f"{url}/artifacts/{name}"), 404)


def test_queued_job_reports_queued_without_artifacts(
    make_env: EnvFactory, video_bytes: bytes
) -> None:
    env = make_env(is_async=True)
    job_id = _post(env, video_bytes).json()["job_id"]
    body = env.client.get(f"/v1/jobs/{job_id}").json()
    assert body["status"] == "queued"
    assert body["progress"] == 0.0
    assert body["artifacts"] == {}


def test_failed_job_reports_error(
    env: Env, video_bytes: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*args: object, **kwargs: object) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(jobs, "analyze_clip", boom)
    job_id = _post(env, video_bytes).json()["job_id"]
    body = env.client.get(f"/v1/jobs/{job_id}").json()
    assert body["status"] == "failed"
    assert body["error"] == "RuntimeError: boom"
    assert body["artifacts"] == {}


def test_failed_job_error_hides_storage_paths(
    env: Env, video_bytes: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unreadable(video: Path, *args: object, **kwargs: object) -> None:
        raise ValueError(f"cannot open video: {video} (in {video.parent})")

    monkeypatch.setattr(jobs, "analyze_clip", unreadable)
    job_id = _post(env, video_bytes).json()["job_id"]
    body = env.client.get(f"/v1/jobs/{job_id}").json()
    assert body["status"] == "failed"
    root = env.settings.storage.root
    assert str(root) not in body["error"]
    assert str(root.resolve()) not in body["error"]
    assert body["error"] == "ValueError: cannot open video: upload (in job)"


def test_get_unknown_job_404_problem_json(env: Env) -> None:
    body = _assert_problem(env.client.get(f"/v1/jobs/{UNKNOWN}"), 404)
    assert body["detail"] == "Job not found."


@pytest.mark.parametrize(
    "job_id", ["abc", "A" * 32, "g" * 32, "a" * 31, "a" * 33, "..%2f" + "a" * 28]
)
def test_malformed_job_id_is_404_not_500(env: Env, job_id: str) -> None:
    for path in (f"/v1/jobs/{job_id}", f"/v1/jobs/{job_id}/artifacts/stats.json"):
        _assert_problem(env.client.get(path), 404)
    _assert_problem(env.client.delete(f"/v1/jobs/{job_id}"), 404)


def test_unknown_route_is_problem_json(env: Env) -> None:
    _assert_problem(env.client.get("/nope"), 404)


def test_wrong_method_is_problem_json(env: Env) -> None:
    _assert_problem(env.client.put(f"/v1/jobs/{UNKNOWN}"), 405)


def test_post_wrong_mime_415(env: Env, video_bytes: bytes) -> None:
    _assert_problem(_post(env, video_bytes, "text/plain"), 415)
    assert not list(env.settings.storage.root.iterdir())


def test_post_non_multipart_415(env: Env) -> None:
    response = env.client.post(
        "/v1/jobs", content=b"{}", headers={"content-type": "application/json"}
    )
    _assert_problem(response, 415)


def test_post_missing_file_field_422(env: Env, video_bytes: bytes) -> None:
    _assert_problem(_post(env, video_bytes, field="other"), 422)
    assert not list(env.settings.storage.root.iterdir())


def test_post_malformed_multipart_422(env: Env) -> None:
    response = env.client.post(
        "/v1/jobs",
        content=b"--x\r\ngarbage",
        headers={"content-type": "multipart/form-data; boundary=x"},
    )
    _assert_problem(response, 422)


def _multipart(video: bytes, *, closed: bool) -> bytes:
    head = (
        b"--x\r\n"
        b'Content-Disposition: form-data; name="file"; filename="clip.mp4"\r\n'
        b"Content-Type: video/mp4\r\n\r\n"
    )
    return head + video + (b"\r\n--x--\r\n" if closed else b"")


def test_post_closed_multipart_body_is_accepted(env: Env, video_bytes: bytes) -> None:
    response = env.client.post(
        "/v1/jobs",
        content=_multipart(video_bytes, closed=True),
        headers={"content-type": "multipart/form-data; boundary=x"},
    )
    assert response.status_code == 202


def test_post_unterminated_multipart_422(env: Env, video_bytes: bytes) -> None:
    response = env.client.post(
        "/v1/jobs",
        content=_multipart(video_bytes, closed=False),
        headers={"content-type": "multipart/form-data; boundary=x"},
    )
    body = _assert_problem(response, 422)
    assert body["title"] == "Malformed upload"
    assert not list(env.settings.storage.root.iterdir())


def test_post_body_without_any_boundary_422(env: Env) -> None:
    response = env.client.post(
        "/v1/jobs",
        content=b"no boundary in here",
        headers={"content-type": "multipart/form-data; boundary=x"},
    )
    body = _assert_problem(response, 422)
    assert body["title"] == "Malformed upload"
    assert "could not be parsed" in str(body["detail"])


def test_post_multipart_without_boundary_422(env: Env) -> None:
    response = env.client.post(
        "/v1/jobs", content=b"", headers={"content-type": "multipart/form-data"}
    )
    _assert_problem(response, 422)


def test_post_not_a_video_422_and_cleaned(env: Env) -> None:
    _assert_problem(_post(env, b"definitely not a video"), 422)
    assert not list(env.settings.storage.root.iterdir())


def test_post_not_a_video_detail_hides_storage_path(env: Env) -> None:
    body = _assert_problem(_post(env, b"definitely not a video"), 422)
    assert body["title"] == "Invalid video"
    root = env.settings.storage.root
    assert str(root) not in str(body)
    assert str(root.resolve()) not in str(body)
    assert body["detail"] == "The file could not be read as a video."


def test_post_too_large_413(make_env: EnvFactory) -> None:
    env = make_env(api=ApiConfig(max_upload_mb=1))
    _assert_problem(_post(env, b"\0" * (BYTES_PER_MIB + 1)), 413)
    assert not list(env.settings.storage.root.iterdir())


def test_upload_aborts_while_streaming_past_limit(
    make_env: EnvFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    written: list[int] = []
    original = app_module.validate_video

    def spy(*args: object, **kwargs: object) -> object:
        written.append(1)
        return original(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(app_module, "validate_video", spy)
    env = make_env(api=ApiConfig(max_upload_mb=1))
    _assert_problem(_post(env, b"\0" * (3 * BYTES_PER_MIB)), 413)
    assert written == []  # rejected before validate_video ever ran


def test_post_exactly_at_limit_is_not_413(make_env: EnvFactory) -> None:
    env = make_env(api=ApiConfig(max_upload_mb=1))
    # Not a video, so 422, but the size gate lets exactly the limit through.
    _assert_problem(_post(env, b"\0" * BYTES_PER_MIB), 422)


def test_post_variable_frame_rate_422(
    env: Env, video_bytes: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    def variable(*_: object) -> None:
        raise VariableFrameRateError("The video has a variable frame rate.")

    monkeypatch.setattr(validation, "check_constant_frame_rate", variable)
    body = _assert_problem(_post(env, video_bytes), 422)
    assert body["title"] == "Variable frame rate"
    assert body["detail"] == "The video has a variable frame rate."
    assert not list(env.settings.storage.root.iterdir())


def test_post_without_ffprobe_is_refused_as_a_server_error(
    env: Env, video_bytes: bytes, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(validation, "check_constant_frame_rate", check_constant_frame_rate)
    monkeypatch.setenv("PATH", str(tmp_path))
    body = _assert_problem(_post(env, video_bytes), 500)
    assert "ffprobe" not in str(body["detail"])
    assert not list(env.settings.storage.root.iterdir())


def test_post_too_long_422(make_env: EnvFactory, synthetic_video: Callable[..., Path]) -> None:
    env = make_env(api=ApiConfig(max_clip_s=1))
    clip = synthetic_video(n_frames=30, fps=10.0)  # 3 s
    body = _assert_problem(_post(env, clip.read_bytes()), 422)
    assert body["title"] == "Clip too long"
    assert not list(env.settings.storage.root.iterdir())


def test_request_validation_error_is_problem_json(env: Env) -> None:
    def echo(number: int) -> int:
        return number

    env.app.add_api_route("/_probe", echo)
    body = _assert_problem(env.client.get("/_probe", params={"number": "x"}), 422)
    assert "number" in str(body["detail"])


def test_artifact_download_200_and_content_type(env: Env, video_bytes: bytes) -> None:
    job_id = _post(env, video_bytes).json()["job_id"]
    expected = {
        ArtifactName.ANNOTATED: "video/mp4",
        ArtifactName.RADAR: "application/json",
        ArtifactName.STATS: "application/json",
        ArtifactName.HEATMAP: "image/png",
    }
    for name, content_type in expected.items():
        response = env.client.get(f"/v1/jobs/{job_id}/artifacts/{name.value}")
        assert response.status_code == 200
        assert response.headers["content-type"].split(";")[0] == content_type
        assert response.content == b"x" * 10


def test_artifact_unknown_name_404(env: Env, video_bytes: bytes) -> None:
    job_id = _post(env, video_bytes).json()["job_id"]
    for name in ("upload", "..%2fupload", "passwd", "STATS.JSON"):
        _assert_problem(env.client.get(f"/v1/jobs/{job_id}/artifacts/{name}"), 404)


def test_artifact_before_done_404(make_env: EnvFactory, video_bytes: bytes) -> None:
    env = make_env(is_async=True)
    job_id = _post(env, video_bytes).json()["job_id"]
    # A partial file left on disk must not be served while the job is not succeeded.
    (env.store.job_dir(job_id) / ArtifactName.STATS.value).write_text("{}")
    _assert_problem(env.client.get(f"/v1/jobs/{job_id}/artifacts/stats.json"), 404)


def test_artifact_unknown_job_404(env: Env) -> None:
    _assert_problem(env.client.get(f"/v1/jobs/{UNKNOWN}/artifacts/stats.json"), 404)


def test_artifact_missing_file_404(env: Env, video_bytes: bytes) -> None:
    job_id = _post(env, video_bytes).json()["job_id"]
    (env.store.job_dir(job_id) / ArtifactName.HEATMAP.value).unlink()
    _assert_problem(env.client.get(f"/v1/jobs/{job_id}/artifacts/heatmap.png"), 404)


def test_delete_queued_cancels(make_env: EnvFactory, video_bytes: bytes) -> None:
    env = make_env(is_async=True)
    job_id = _post(env, video_bytes).json()["job_id"]
    assert env.client.delete(f"/v1/jobs/{job_id}").status_code == 204
    assert not env.store.job_dir(job_id).exists()
    assert not env.redis.exists(Job.key_for(job_id))
    _assert_problem(env.client.get(f"/v1/jobs/{job_id}"), 404)


def test_delete_finished_removes_artifacts(env: Env, video_bytes: bytes) -> None:
    job_id = _post(env, video_bytes).json()["job_id"]
    response = env.client.delete(f"/v1/jobs/{job_id}")
    assert response.status_code == 204
    assert response.content == b""
    assert not env.store.job_dir(job_id).exists()
    _assert_problem(env.client.get(f"/v1/jobs/{job_id}"), 404)
    _assert_problem(env.client.get(f"/v1/jobs/{job_id}/artifacts/stats.json"), 404)


def test_delete_unknown_job_404(env: Env) -> None:
    _assert_problem(env.client.delete(f"/v1/jobs/{UNKNOWN}"), 404)


def test_unexpected_error_is_500_problem_without_traceback(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(job_id: str) -> None:
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(env.jobs, "get", boom)
    body = _assert_problem(env.client.get(f"/v1/jobs/{UNKNOWN}"), 500)
    assert "secret" not in str(body)
    assert "Traceback" not in str(body)


def test_openapi_lists_v1_routes(env: Env) -> None:
    schema = env.client.get("/openapi.json").json()
    paths = schema["paths"]
    assert set(paths["/v1/jobs"]) == {"post"}
    assert set(paths["/v1/jobs/{job_id}"]) == {"get", "delete"}
    assert set(paths["/v1/jobs/{job_id}/artifacts/{name}"]) == {"get"}
    assert "multipart/form-data" in paths["/v1/jobs"]["post"]["requestBody"]["content"]
    assert "202" in paths["/v1/jobs"]["post"]["responses"]


def test_openapi_does_not_promise_every_artifact(env: Env) -> None:
    spec = env.client.get("/openapi.json").json()
    assert "radar" not in spec["info"]["summary"]
    links = spec["components"]["schemas"]["JobStatusResponse"]["properties"]["artifacts"]
    assert "only when the job ran the pitch model" in links["description"]


def test_openapi_says_where_the_team_colours_are(env: Env) -> None:
    spec = env.client.get("/openapi.json").json()
    links = spec["components"]["schemas"]["JobStatusResponse"]["properties"]["artifacts"]
    assert "`team_colors`" in links["description"]


def test_openapi_status_description_explains_cancelled(env: Env) -> None:
    schema = env.client.get("/openapi.json").json()
    status = schema["components"]["schemas"]["JobStatusResponse"]["properties"]["status"]
    assert "cancelled" in status["description"]
    assert "outside the API" in status["description"]
