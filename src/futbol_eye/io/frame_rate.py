"""Constant frame rate check, on the packet timestamps that `ffprobe` reads from the file.

The pipeline takes frame `i` to be shown at `i / fps`. The check verifies just that, instead of
comparing the rates that the container declares, which differ on some constant rate files and agree
on some variable rate ones.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from futbol_eye.config import VideoConfig
from futbol_eye.io.video import InvalidVideoError

UNREADABLE_TIMESTAMPS = "The frame timestamps of the video could not be read."


class VariableFrameRateError(InvalidVideoError):
    """The frames are not evenly spaced in time. The message names no path."""


class FfprobeMissingError(RuntimeError):
    """`ffprobe` is not installed: a fault of the installation, not of the video."""


def build_ffprobe_args(ffprobe: str, path: Path) -> list[str]:
    """Command line that lists the packet timestamps of the first video stream as JSON."""
    return [
        ffprobe,
        "-v", "error",
        "-select_streams", "V:0",  # V: video without cover art
        "-show_entries", "packet=pts_time",
        "-of", "json",
        "-i", str(path),
    ]  # fmt: skip


def _frame_times(path: Path, timeout_s: float) -> list[float]:
    """Presentation times in display order, s."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        raise FfprobeMissingError(
            "ffprobe was not found on PATH; install ffmpeg to check the frame rate"
        )
    try:
        result = subprocess.run(
            build_ffprobe_args(ffprobe, path),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=timeout_s,
            check=True,
        )
        # A packet without a timestamp has no `pts_time` key.
        return sorted(float(packet["pts_time"]) for packet in json.loads(result.stdout)["packets"])
    except (subprocess.SubprocessError, ValueError, KeyError) as exc:
        raise InvalidVideoError(UNREADABLE_TIMESTAMPS) from exc


def check_constant_frame_rate(path: Path, fps: float, cfg: VideoConfig) -> None:
    """Raise `VariableFrameRateError` when a frame is too far from its place at a constant `fps`.

    Raises `InvalidVideoError` when the timestamps cannot be read within the time limit, and
    `FfprobeMissingError` without ffprobe: the check is never skipped. No message names the path.
    """
    times = _frame_times(path, cfg.ffprobe_timeout_s)
    if not times:
        raise InvalidVideoError(UNREADABLE_TIMESTAMPS)
    drift_s = max(abs(t - times[0] - i / fps) for i, t in enumerate(times))
    if drift_s * fps > cfg.max_timestamp_drift_frames:
        raise VariableFrameRateError(
            f"The video has a variable frame rate: a frame is {drift_s:.2f} s away from its place "
            f"at a constant {fps:.2f} fps. Convert the video to a constant frame rate."
        )
