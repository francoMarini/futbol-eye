import json
import os
import shutil
import stat
import subprocess
from pathlib import Path

import numpy as np
import pytest

from futbol_eye.render.encode import PAD_FILTER, H264Writer, build_ffmpeg_args


def _fake_ffmpeg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: str) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    exe = bin_dir / "ffmpeg"
    exe.write_text(f"#!/bin/sh\n{body}\n")
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}/bin{os.pathsep}/usr/bin")


def _frame(w: int, h: int) -> np.ndarray:
    return np.zeros((h, w, 3), dtype=np.uint8)


def test_build_args_contains_codec_pixfmt_faststart_and_pad() -> None:
    args = build_ffmpeg_args("ffmpeg", Path("out.mp4"), 25.0, (641, 361))
    assert args[0] == "ffmpeg"
    assert args[args.index("-c:v") + 1] == "libx264"
    assert args.count("-pix_fmt") == 2
    assert args[len(args) - 1 - args[::-1].index("-pix_fmt") + 1] == "yuv420p"
    assert args[args.index("-movflags") + 1] == "+faststart"
    assert args[args.index("-s") + 1] == "641x361"
    assert args[args.index("-vf") + 1] == PAD_FILTER == "pad=ceil(iw/2)*2:ceil(ih/2)*2"
    assert args[args.index("-f") + 1] == "rawvideo"
    assert args[-1] == "out.mp4"


def test_missing_ffmpeg_raises_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", "")
    with pytest.raises(RuntimeError, match="ffmpeg"):
        H264Writer(Path("x.mp4"), 25.0, (64, 48))


def test_invalid_size_and_fps(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _fake_ffmpeg(tmp_path, monkeypatch, "cat >/dev/null")
    with pytest.raises(ValueError, match="size"):
        H264Writer(tmp_path / "x.mp4", 25.0, (0, 48))
    with pytest.raises(ValueError, match="fps"):
        H264Writer(tmp_path / "x.mp4", 0.0, (64, 48))
    with pytest.raises(ValueError, match="fps must be positive and finite"):
        H264Writer(tmp_path / "x.mp4", float("nan"), (64, 48))


def test_write_validates_frames(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _fake_ffmpeg(tmp_path, monkeypatch, "cat >/dev/null")
    with H264Writer(tmp_path / "x.mp4", 25.0, (64, 48)) as w:
        with pytest.raises(ValueError, match="shape"):
            w.write(_frame(48, 64))
        with pytest.raises(ValueError, match="dtype"):
            w.write(np.zeros((48, 64, 3), dtype=np.float32))
        w.write(_frame(64, 48))


def test_write_outside_context_raises(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _fake_ffmpeg(tmp_path, monkeypatch, "cat >/dev/null")
    with pytest.raises(RuntimeError, match="not open"):
        H264Writer(tmp_path / "x.mp4", 25.0, (64, 48)).write(_frame(64, 48))


def test_nonzero_exit_raises_with_stderr_tail(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _fake_ffmpeg(tmp_path, monkeypatch, "cat >/dev/null; echo 'boom: bad codec' >&2; exit 3")
    with (
        pytest.raises(RuntimeError, match=r"code 3.*boom: bad codec"),
        H264Writer(tmp_path / "x.mp4", 25.0, (64, 48)) as w,
    ):
        w.write(_frame(64, 48))


def _write_many(path: Path, size: tuple[int, int], n: int) -> None:
    frame = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    with H264Writer(path, 25.0, size) as w:
        for _ in range(n):
            w.write(frame)


def test_early_exit_reports_stderr(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _fake_ffmpeg(tmp_path, monkeypatch, "echo 'early death' >&2; exit 1")
    with pytest.raises(RuntimeError, match="early death"):
        _write_many(tmp_path / "x.mp4", (1920, 1080), 200)


def _raise_in_body(writer: H264Writer, procs: list[subprocess.Popen[bytes]]) -> None:
    with writer:
        assert writer._proc is not None
        procs.append(writer._proc)
        raise KeyError("body")


def test_body_exception_kills_process_and_propagates(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _fake_ffmpeg(tmp_path, monkeypatch, "exec sleep 60")
    procs: list[subprocess.Popen[bytes]] = []
    with pytest.raises(KeyError):
        _raise_in_body(H264Writer(tmp_path / "x.mp4", 25.0, (64, 48)), procs)
    assert procs[0].poll() is not None


def test_successful_close_with_fake(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _fake_ffmpeg(tmp_path, monkeypatch, "cat >/dev/null")
    with H264Writer(tmp_path / "x.mp4", 25.0, (64, 48)) as w:
        w.write(_frame(64, 48))


def test_h264_writer_produces_h264(tmp_path: Path) -> None:
    have = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
    if not have:
        if os.environ.get("FUTBOL_EYE_REQUIRE_FFMPEG") == "1":
            pytest.fail("FUTBOL_EYE_REQUIRE_FFMPEG=1 but ffmpeg/ffprobe is not on PATH")
        pytest.skip("ffmpeg/ffprobe not installed")
    out = tmp_path / "out.mp4"
    with H264Writer(out, 25.0, (65, 49)) as w:  # odd size exercises the pad filter
        for i in range(10):
            frame = _frame(65, 49)
            frame[:, :, 2] = i * 20
            w.write(frame)
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=codec_name,pix_fmt,width,height,nb_frames",
            "-of", "json", str(out),
        ],
        capture_output=True,
        text=True,
        check=True,
    )  # fmt: skip
    stream = json.loads(probe.stdout)["streams"][0]
    assert stream["codec_name"] == "h264"
    assert stream["pix_fmt"] == "yuv420p"
    assert (stream["width"], stream["height"]) == (66, 50)
    assert int(stream["nb_frames"]) == 10
