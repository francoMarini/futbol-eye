from collections.abc import Callable, Iterator
from pathlib import Path

import cv2
import numpy as np
import pytest
import structlog

from futbol_eye.config import load_settings


@pytest.fixture(autouse=True)
def _isolate_global_state() -> Iterator[None]:
    load_settings.cache_clear()
    yield
    load_settings.cache_clear()
    structlog.reset_defaults()


SyntheticVideoFactory = Callable[..., Path]


@pytest.fixture
def synthetic_video(tmp_path: Path) -> SyntheticVideoFactory:
    """Factory writing a small MJPG clip of moving gray frames into a tmp dir."""

    def make(*, width: int = 64, height: int = 48, n_frames: int = 10, fps: float = 10.0) -> Path:
        path = tmp_path / f"synthetic_{width}x{height}_{n_frames}.avi"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), fps, (width, height))
        assert writer.isOpened()
        try:
            for i in range(n_frames):
                frame = np.full((height, width, 3), (20 + 10 * i) % 256, dtype=np.uint8)
                writer.write(frame)
        finally:
            writer.release()
        return path

    return make
