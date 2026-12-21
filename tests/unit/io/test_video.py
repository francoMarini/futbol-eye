from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from futbol_eye.io.video import InvalidVideoError, iter_frames, probe

SyntheticVideoFactory = Callable[..., Path]


class _FakeCapture:
    def __init__(self, props: dict[int, float], *, opened: bool = True) -> None:
        self._props = props
        self._opened = opened
        self.released = False

    def isOpened(self) -> bool:  # noqa: N802
        return self._opened

    def get(self, prop: int) -> float:
        return self._props.get(prop, 0.0)

    def release(self) -> None:
        self.released = True


def _props(
    fps: float, frames: float = 10, width: float = 64, height: float = 48
) -> dict[int, float]:
    return {
        cv2.CAP_PROP_FPS: fps,
        cv2.CAP_PROP_FRAME_COUNT: frames,
        cv2.CAP_PROP_FRAME_WIDTH: width,
        cv2.CAP_PROP_FRAME_HEIGHT: height,
    }


def _patch_capture(monkeypatch: pytest.MonkeyPatch, cap: _FakeCapture) -> None:
    def factory(*_args: Any) -> _FakeCapture:
        return cap

    monkeypatch.setattr("futbol_eye.io.video.cv2.VideoCapture", factory)


def test_probe_synthetic_video(synthetic_video: SyntheticVideoFactory) -> None:
    info = probe(synthetic_video(width=64, height=48, n_frames=10, fps=10.0))
    assert (info.width, info.height, info.n_frames) == (64, 48, 10)
    assert info.fps == pytest.approx(10.0)


def test_probe_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(InvalidVideoError, match="cannot open"):
        probe(tmp_path / "nope.mp4")


@pytest.mark.parametrize("fps", [0.0, -5.0, float("nan"), float("inf")])
def test_probe_rejects_zero_fps(monkeypatch: pytest.MonkeyPatch, fps: float) -> None:
    cap = _FakeCapture(_props(fps))
    _patch_capture(monkeypatch, cap)
    with pytest.raises(InvalidVideoError, match="frame rate"):
        probe(Path("fake.mp4"))
    assert cap.released


@pytest.mark.parametrize("frames", [0.0, -1.0, float("nan")])
def test_probe_rejects_unreadable_frame_count(
    monkeypatch: pytest.MonkeyPatch, frames: float
) -> None:
    _patch_capture(monkeypatch, _FakeCapture(_props(25.0, frames)))
    with pytest.raises(InvalidVideoError, match="frames"):
        probe(Path("fake.mp4"))


@pytest.mark.parametrize(("width", "height"), [(0.0, 48.0), (64.0, 0.0)])
def test_probe_rejects_zero_dimensions(
    monkeypatch: pytest.MonkeyPatch, width: float, height: float
) -> None:
    _patch_capture(monkeypatch, _FakeCapture(_props(25.0, 10, width, height)))
    with pytest.raises(InvalidVideoError, match="size"):
        probe(Path("fake.mp4"))


def test_iter_frames_downscales_to_720(synthetic_video: SyntheticVideoFactory) -> None:
    path = synthetic_video(width=1920, height=1080, n_frames=3)
    frames = list(iter_frames(path, 720))
    assert len(frames) == 3
    assert all(f.shape == (720, 1280, 3) and f.dtype == np.uint8 for f in frames)


def test_iter_frames_never_upscales(synthetic_video: SyntheticVideoFactory) -> None:
    path = synthetic_video(width=320, height=240, n_frames=3)
    frames = list(iter_frames(path, 720))
    assert [f.shape for f in frames] == [(240, 320, 3)] * 3


def test_iter_frames_keeps_portrait_native(synthetic_video: SyntheticVideoFactory) -> None:
    path = synthetic_video(width=360, height=640, n_frames=2)
    assert all(f.shape == (640, 360, 3) for f in iter_frames(path, 720))


def test_iter_frames_rejects_bad_target_height(synthetic_video: SyntheticVideoFactory) -> None:
    with pytest.raises(ValueError, match="target_height"):
        list(iter_frames(synthetic_video(), 0))


def test_iter_frames_rejects_unreadable_file(tmp_path: Path) -> None:
    with pytest.raises(InvalidVideoError, match="cannot open"):
        list(iter_frames(tmp_path / "nope.mp4", 720))


def test_iter_frames_releases_capture_when_abandoned(monkeypatch: pytest.MonkeyPatch) -> None:
    class Cap(_FakeCapture):
        def read(self) -> tuple[bool, np.ndarray]:
            return True, np.zeros((48, 64, 3), dtype=np.uint8)

    cap = Cap(_props(25.0))
    _patch_capture(monkeypatch, cap)
    gen = iter_frames(Path("fake.mp4"), 720)
    next(gen)
    gen.close()
    assert cap.released
