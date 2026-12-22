"""The constant frame rate check, with a stand-in ffprobe and, where installed, the real one."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

from futbol_eye.config import VideoConfig
from futbol_eye.io.frame_rate import (
    FfprobeMissingError,
    VariableFrameRateError,
    check_constant_frame_rate,
)
from futbol_eye.io.video import InvalidVideoError, probe

CFG = VideoConfig()
FPS = 25.0
E2E_CLIP = Path(__file__).parents[2] / "fixtures" / "e2e_clip.mp4"


def _fake_ffprobe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: str) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    exe = bin_dir / "ffprobe"
    exe.write_text(f"#!/bin/sh\n{body}\n")
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}/bin{os.pathsep}/usr/bin")


def _fake_times(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, times: list[float | None], digits: int = 6
) -> Path:
    """Make ffprobe report one packet per time; None is a packet without a timestamp."""
    packets = [{} if t is None else {"pts_time": f"{t:.{digits}f}"} for t in times]
    report = tmp_path / "report.json"
    report.write_text(json.dumps({"packets": packets}))
    _fake_ffprobe(tmp_path, monkeypatch, f"cat '{report}'")
    return tmp_path / "clip.mp4"


def test_constant_rate_passes_in_decoding_order_and_from_any_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # With B-frames, packets are stored in decoding order.
    order = [i + d for i in range(0, 300, 4) for d in (0, 3, 1, 2)]
    path = _fake_times(tmp_path, monkeypatch, [7.0 + i / FPS for i in order])
    check_constant_frame_rate(path, FPS, CFG)


def test_one_dropped_frame_passes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Milliseconds, as in Matroska, at a rate whose period is not a whole number of them.
    fps = 60000 / 1001
    times = [i / fps for i in range(1800) if i != 700]
    check_constant_frame_rate(_fake_times(tmp_path, monkeypatch, times, 3), fps, CFG)


def test_variable_rate_is_rejected_without_a_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    times = [i / 25 for i in range(25)] + [1 + i / 12.5 for i in range(25)]
    path = _fake_times(tmp_path, monkeypatch, times)
    with pytest.raises(VariableFrameRateError, match="variable frame rate") as caught:
        check_constant_frame_rate(path, 50 / 3, CFG)
    assert "/" not in str(caught.value)
    assert path.name not in str(caught.value)


def test_the_tolerance_is_configured_in_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    times = [i / FPS for i in range(100) if i not in {40, 41, 42}]
    path = _fake_times(tmp_path, monkeypatch, times)
    with pytest.raises(VariableFrameRateError):
        check_constant_frame_rate(path, FPS, CFG)
    check_constant_frame_rate(path, FPS, VideoConfig(max_timestamp_drift_frames=3.5))


@pytest.mark.parametrize("times", [[], [0.0, None, 0.08]], ids=["no packets", "no timestamp"])
def test_missing_timestamps_are_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, times: list[float | None]
) -> None:
    path = _fake_times(tmp_path, monkeypatch, times)
    with pytest.raises(InvalidVideoError, match="timestamps"):
        check_constant_frame_rate(path, FPS, CFG)


@pytest.mark.parametrize("body", ["exit 1", "echo not json"])
def test_ffprobe_failure_is_an_invalid_video(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: str
) -> None:
    _fake_ffprobe(tmp_path, monkeypatch, body)
    with pytest.raises(InvalidVideoError, match="timestamps"):
        check_constant_frame_rate(tmp_path / "clip.mp4", FPS, CFG)


def test_ffprobe_is_stopped_at_the_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_ffprobe(tmp_path, monkeypatch, "exec sleep 60")
    with pytest.raises(InvalidVideoError, match="timestamps"):
        check_constant_frame_rate(tmp_path / "clip.mp4", FPS, VideoConfig(ffprobe_timeout_s=0.2))


def test_missing_ffprobe_is_an_error_and_not_a_skipped_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(FfprobeMissingError, match="ffprobe was not found"):
        check_constant_frame_rate(tmp_path / "clip.mp4", FPS, CFG)
    # Not an `InvalidVideoError`: the clip is not at fault, so the API must not answer 422.
    assert not issubclass(FfprobeMissingError, InvalidVideoError)


def test_file_names_reach_ffprobe_as_one_argument(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    received = tmp_path / "args"
    body = f'printf \'%s\\n\' "$@" > \'{received}\'; echo \'{{"packets": [{{"pts_time": "0"}}]}}\''
    _fake_ffprobe(tmp_path, monkeypatch, body)
    path = tmp_path / "a b; touch pwned.mp4"
    check_constant_frame_rate(path, FPS, CFG)
    assert str(path) in received.read_text().splitlines()


# --- real ffmpeg -------------------------------------------------------------------------


def _encode(path: Path, frames: str, rate: int = 25) -> Path:
    """Encode 3 s of a test pattern, keeping the original timestamps of the selected `frames`."""
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        if os.environ.get("FUTBOL_EYE_REQUIRE_FFMPEG") == "1":
            pytest.fail("FUTBOL_EYE_REQUIRE_FFMPEG=1 but ffmpeg/ffprobe is not on PATH")
        pytest.skip("ffmpeg/ffprobe not installed")
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", f"testsrc=rate={rate}:duration=3:size=128x96",
            "-vf", f"select='{frames}'", "-fps_mode", "vfr",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path),
        ],
        check=True,
    )  # fmt: skip
    return path


def _check(path: Path) -> None:
    check_constant_frame_rate(path, probe(path).fps, CFG)


@pytest.mark.parametrize("rate", [25, 30, 60])
@pytest.mark.parametrize("name", ["clip.mp4", "clip.mkv"])
def test_real_constant_rate_passes(tmp_path: Path, name: str, rate: int) -> None:
    _check(_encode(tmp_path / name, "1", rate))


@pytest.mark.parametrize("name", ["clip.mp4", "clip.mkv"])
def test_real_dropped_frame_passes(tmp_path: Path, name: str) -> None:
    _check(_encode(tmp_path / name, "not(eq(n,30))"))


@pytest.mark.parametrize("name", ["clip.mp4", "clip.mkv"])
def test_real_variable_rate_is_rejected(tmp_path: Path, name: str) -> None:
    # 25 fps for the first second, then every second frame.
    clip = _encode(tmp_path / name, "lt(n,25)+not(mod(n,2))")
    with pytest.raises(VariableFrameRateError):
        _check(clip)


def test_real_e2e_fixture_passes(tmp_path: Path) -> None:
    _encode(tmp_path / "probe.mp4", "1")  # skips, or fails in CI, without ffmpeg
    _check(E2E_CLIP)
