from collections.abc import Callable
from pathlib import Path

import cv2
import pytest

from futbol_eye.api.validation import (
    ClipTooLong,
    InputRejected,
    InvalidVideo,
    PayloadTooLarge,
    ResolutionTooHigh,
    UnsupportedMediaType,
    validate_video,
)
from futbol_eye.config import ApiConfig

SyntheticVideoFactory = Callable[..., Path]
CFG = ApiConfig()
SMALL = 1024


def test_accepts_short_720p(synthetic_video: SyntheticVideoFactory) -> None:
    path = synthetic_video(width=1280, height=720, n_frames=10, fps=10.0)
    info = validate_video(path, "video/mp4", SMALL, CFG)
    assert (info.width, info.height) == (1280, 720)


def test_accepts_media_type_with_parameters(synthetic_video: SyntheticVideoFactory) -> None:
    path = synthetic_video()
    validate_video(path, "Video/MP4; codecs=avc1", SMALL, CFG)


def test_rejects_wrong_mime(synthetic_video: SyntheticVideoFactory) -> None:
    with pytest.raises(UnsupportedMediaType) as exc:
        validate_video(synthetic_video(), "image/png", SMALL, CFG)
    assert exc.value.status == 415


def test_rejects_oversize(synthetic_video: SyntheticVideoFactory) -> None:
    limit = CFG.max_upload_mb * 1024 * 1024
    path = synthetic_video()
    validate_video(path, "video/mp4", limit, CFG)
    with pytest.raises(PayloadTooLarge) as exc:
        validate_video(path, "video/mp4", limit + 1, CFG)
    assert exc.value.status == 413


def test_rejects_31_seconds(synthetic_video: SyntheticVideoFactory) -> None:
    validate_video(synthetic_video(n_frames=30, fps=1.0), "video/mp4", SMALL, CFG)
    with pytest.raises(ClipTooLong) as exc:
        validate_video(synthetic_video(n_frames=31, fps=1.0), "video/mp4", SMALL, CFG)
    assert exc.value.status == 422
    assert "31.0 s" in exc.value.detail


def test_rejects_1440p(synthetic_video: SyntheticVideoFactory) -> None:
    with pytest.raises(ResolutionTooHigh) as exc:
        validate_video(
            synthetic_video(width=2560, height=1440, n_frames=2), "video/mp4", SMALL, CFG
        )
    assert exc.value.status == 422


def test_rejects_zero_fps(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    class _Cap:
        def isOpened(self) -> bool:  # noqa: N802
            return True

        def get(self, prop: int) -> float:
            return {
                cv2.CAP_PROP_FPS: 0.0,
                cv2.CAP_PROP_FRAME_COUNT: 10.0,
                cv2.CAP_PROP_FRAME_WIDTH: 64.0,
                cv2.CAP_PROP_FRAME_HEIGHT: 48.0,
            }[prop]

        def release(self) -> None:
            pass

    monkeypatch.setattr("futbol_eye.io.video.cv2.VideoCapture", lambda *_a: _Cap())
    with pytest.raises(InvalidVideo) as exc:
        validate_video(tmp_path / "x.mp4", "video/mp4", SMALL, CFG)
    assert exc.value.status == 422


def test_rejects_undecodable_file(tmp_path: Path) -> None:
    path = tmp_path / "junk.mp4"
    path.write_bytes(b"not a video")
    with pytest.raises(InvalidVideo):
        validate_video(path, "video/mp4", SMALL, CFG)


def test_portrait_video_is_accepted(synthetic_video: SyntheticVideoFactory) -> None:
    path = synthetic_video(width=360, height=640, n_frames=5)
    info = validate_video(path, "video/mp4", SMALL, CFG)
    assert (info.width, info.height) == (360, 640)


def test_portrait_judged_by_short_side(synthetic_video: SyntheticVideoFactory) -> None:
    path = synthetic_video(width=1440, height=2560, n_frames=2)
    with pytest.raises(ResolutionTooHigh):
        validate_video(path, "video/mp4", SMALL, CFG)


def test_cheap_checks_run_before_decoding(tmp_path: Path) -> None:
    missing = tmp_path / "missing.mp4"
    with pytest.raises(UnsupportedMediaType):
        validate_video(missing, "text/plain", SMALL, CFG)
    with pytest.raises(PayloadTooLarge):
        validate_video(missing, "video/mp4", 10**12, CFG)


def test_rejections_share_a_base_class() -> None:
    classes = (UnsupportedMediaType, PayloadTooLarge, ClipTooLong, ResolutionTooHigh, InvalidVideo)
    for cls in classes:
        assert issubclass(cls, InputRejected)


def test_mixed_case_allowed_media_types_still_match(
    synthetic_video: SyntheticVideoFactory,
) -> None:
    cfg = ApiConfig(allowed_media_types=frozenset({"Video/MP4", " VIDEO/WebM "}))
    assert cfg.allowed_media_types == {"video/mp4", "video/webm"}
    validate_video(synthetic_video(), "video/mp4", SMALL, cfg)
    validate_video(synthetic_video(), "Video/WEBM", SMALL, cfg)
