"""H.264 encoding through an ffmpeg subprocess fed with raw BGR frames.

libx264 with yuv420p needs even dimensions, so an odd width or height is padded by one pixel
(on the right or bottom edge, see `PAD_FILTER`). The MP4 can therefore be 1 px wider or taller
than the frames written. The pipeline writes frames at the processing size (downscaled to
`processing_height` when the source is taller, never upscaled), so the MP4 can be smaller than
the `ClipInfo` size in the stats document, which records the source frame size.
"""

from __future__ import annotations

import contextlib
import shutil
import subprocess
import tempfile
from pathlib import Path
from types import TracebackType
from typing import IO, Self

import numpy as np
from numpy.typing import NDArray

from futbol_eye.domain.timing import check_fps

_BGR_CHANNELS = 3
_STDERR_TAIL_CHARS = 2000
# Seconds to wait for ffmpeg to exit after its input pipe broke, before killing it.
_WAIT_TIMEOUT_S = 10.0
# libx264 with yuv420p needs even dimensions: pad odd sizes by one pixel (bottom/right).
PAD_FILTER = "pad=ceil(iw/2)*2:ceil(ih/2)*2"


def build_ffmpeg_args(ffmpeg: str, path: Path, fps: float, size: tuple[int, int]) -> list[str]:
    """Command line for encoding raw BGR frames of `size` (width, height) from stdin."""
    width, height = size
    return [
        ffmpeg,
        "-y",
        "-loglevel", "error",
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}",
        "-r", repr(float(fps)),
        "-i", "-",
        "-vf", PAD_FILTER,
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(path),
    ]  # fmt: skip


class H264Writer:
    """Context manager writing BGR uint8 frames of a fixed size to an H.264 MP4.

    Odd sizes are padded to even, so the file can be 1 px larger than `size` (module docstring).
    """

    def __init__(self, path: Path, fps: float, size: tuple[int, int]) -> None:
        width, height = size
        if width <= 0 or height <= 0:
            raise ValueError(f"size must be positive, got {size}")
        check_fps(fps)
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError("ffmpeg was not found on PATH; install ffmpeg to encode video")
        self._args = build_ffmpeg_args(ffmpeg, path, fps, size)
        self._size = size
        self._proc: subprocess.Popen[bytes] | None = None
        self._stderr: IO[bytes] | None = None

    def __enter__(self) -> Self:
        self._stderr = tempfile.TemporaryFile()
        try:
            self._proc = subprocess.Popen(
                self._args, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self._stderr
            )
        except BaseException:
            self._stderr.close()
            self._stderr = None
            raise
        return self

    def _stderr_tail(self) -> str:
        if self._stderr is None:
            return ""
        self._stderr.seek(0)
        return self._stderr.read().decode(errors="replace")[-_STDERR_TAIL_CHARS:].strip()

    def _reap(self, proc: subprocess.Popen[bytes]) -> None:
        """Close the pipe and wait for ffmpeg; kill it if it does not exit in time."""
        with contextlib.suppress(OSError):
            if proc.stdin is not None:
                proc.stdin.close()
        try:
            proc.wait(timeout=_WAIT_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    def write(self, frame: NDArray[np.uint8]) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise RuntimeError("H264Writer is not open; use it as a context manager")
        width, height = self._size
        if frame.dtype != np.uint8:
            raise ValueError(f"frame dtype must be uint8, got {frame.dtype}")
        if frame.shape != (height, width, _BGR_CHANNELS):
            raise ValueError(
                f"frame shape must be {(height, width, _BGR_CHANNELS)}, got {frame.shape}"
            )
        try:
            proc.stdin.write(np.ascontiguousarray(frame).data)
        except BrokenPipeError as exc:
            self._reap(proc)
            raise RuntimeError(f"ffmpeg exited early: {self._stderr_tail()}") from exc

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        proc = self._proc
        assert proc is not None
        try:
            if exc_type is not None:
                with contextlib.suppress(OSError):
                    if proc.stdin is not None:
                        proc.stdin.close()
                proc.kill()
                proc.wait()
                return
            with contextlib.suppress(OSError):
                if proc.stdin is not None:
                    proc.stdin.close()
            code = proc.wait()
            if code != 0:
                raise RuntimeError(f"ffmpeg exited with code {code}: {self._stderr_tail()}")
        finally:
            if self._stderr is not None:
                self._stderr.close()
            self._proc = None
