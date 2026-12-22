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
    VariableFrameRate,
    validate_video,
)
from futbol_eye.config import ApiConfig, VideoConfig
from futbol_eye.io.frame_rate import FfprobeMissingError, VariableFrameRateError
from futbol_eye.io.video import InvalidVideoError

SyntheticVideoFactory = Callable[..., Path]
CFG = ApiConfig()
VIDEO = VideoConfig()
SMALL = 1024
CHECK = "futbol_eye.api.validation.check_constant_frame_rate"


@pytest.fixture(autouse=True)
def frame_rate_checks(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Path, float, VideoConfig]]:
    """Replace the ffprobe check, which has its own tests, with one that records and passes."""
    calls: list[tuple[Path, float, VideoConfig]] = []
    monkeypatch.setattr(CHECK, lambda *args: calls.append(args))
    return calls


def _failing_check(monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    def fail(*_: object) -> None:
        raise error

    monkeypatch.setattr(CHECK, fail)


def test_accepts_short_720p(synthetic_video: SyntheticVideoFactory) -> None:
    path = synthetic_video(width=1280, height=720, n_frames=10, fps=10.0)
    info = validate_video(path, "video/mp4", SMALL, CFG, VIDEO)
    assert (info.width, info.height) == (1280, 720)


def test_accepts_media_type_with_parameters(synthetic_video: SyntheticVideoFactory) -> None:
    path = synthetic_video()
    validate_video(path, "Video/MP4; codecs=avc1", SMALL, CFG, VIDEO)


def test_rejects_wrong_mime(synthetic_video: SyntheticVideoFactory) -> None:
    with pytest.raises(UnsupportedMediaType) as exc:
        validate_video(synthetic_video(), "image/png", SMALL, CFG, VIDEO)
    assert exc.value.status == 415


def test_rejects_oversize(synthetic_video: SyntheticVideoFactory) -> None:
    limit = CFG.max_upload_mb * 1024 * 1024
    path = synthetic_video()
    validate_video(path, "video/mp4", limit, CFG, VIDEO)
    with pytest.raises(PayloadTooLarge) as exc:
        validate_video(path, "video/mp4", limit + 1, CFG, VIDEO)
    assert exc.value.status == 413


def test_rejects_31_seconds(synthetic_video: SyntheticVideoFactory) -> None:
    validate_video(synthetic_video(n_frames=30, fps=1.0), "video/mp4", SMALL, CFG, VIDEO)
    with pytest.raises(ClipTooLong) as exc:
        validate_video(synthetic_video(n_frames=31, fps=1.0), "video/mp4", SMALL, CFG, VIDEO)
    assert exc.value.status == 422
    assert "31.0 s" in exc.value.detail


def test_rejects_1440p(synthetic_video: SyntheticVideoFactory) -> None:
    with pytest.raises(ResolutionTooHigh) as exc:
        validate_video(
            synthetic_video(width=2560, height=1440, n_frames=2),
            "video/mp4",
            SMALL,
            CFG,
            VIDEO,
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
        validate_video(tmp_path / "x.mp4", "video/mp4", SMALL, CFG, VIDEO)
    assert exc.value.status == 422


def test_rejects_undecodable_file(tmp_path: Path) -> None:
    path = tmp_path / "junk.mp4"
    path.write_bytes(b"not a video")
    with pytest.raises(InvalidVideo):
        validate_video(path, "video/mp4", SMALL, CFG, VIDEO)


def test_portrait_video_is_accepted(synthetic_video: SyntheticVideoFactory) -> None:
    path = synthetic_video(width=360, height=640, n_frames=5)
    info = validate_video(path, "video/mp4", SMALL, CFG, VIDEO)
    assert (info.width, info.height) == (360, 640)


def test_portrait_judged_by_short_side(synthetic_video: SyntheticVideoFactory) -> None:
    path = synthetic_video(width=1440, height=2560, n_frames=2)
    with pytest.raises(ResolutionTooHigh):
        validate_video(path, "video/mp4", SMALL, CFG, VIDEO)


def test_cheap_checks_run_before_decoding(tmp_path: Path) -> None:
    missing = tmp_path / "missing.mp4"
    with pytest.raises(UnsupportedMediaType):
        validate_video(missing, "text/plain", SMALL, CFG, VIDEO)
    with pytest.raises(PayloadTooLarge):
        validate_video(missing, "video/mp4", 10**12, CFG, VIDEO)


def test_rejections_share_a_base_class() -> None:
    classes = (UnsupportedMediaType, PayloadTooLarge, ClipTooLong, ResolutionTooHigh, InvalidVideo)
    for cls in classes:
        assert issubclass(cls, InputRejected)


def test_mixed_case_allowed_media_types_still_match(
    synthetic_video: SyntheticVideoFactory,
) -> None:
    cfg = ApiConfig(allowed_media_types=frozenset({"Video/MP4", " VIDEO/WebM "}))
    assert cfg.allowed_media_types == {"video/mp4", "video/webm"}
    validate_video(synthetic_video(), "video/mp4", SMALL, cfg, VIDEO)
    validate_video(synthetic_video(), "Video/WEBM", SMALL, cfg, VIDEO)


def test_frame_rate_is_checked_last_at_the_rate_the_pipeline_uses(
    synthetic_video: SyntheticVideoFactory,
    frame_rate_checks: list[tuple[Path, float, VideoConfig]],
) -> None:
    with pytest.raises(ClipTooLong):
        validate_video(synthetic_video(n_frames=31, fps=1.0), "video/mp4", SMALL, CFG, VIDEO)
    assert frame_rate_checks == []
    path = synthetic_video()
    info = validate_video(path, "video/mp4", SMALL, CFG, VIDEO)
    assert frame_rate_checks == [(path, info.fps, VIDEO)]


def test_rejects_variable_frame_rate_with_its_own_message(
    synthetic_video: SyntheticVideoFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    _failing_check(monkeypatch, VariableFrameRateError("The video has a variable frame rate."))
    with pytest.raises(VariableFrameRate) as exc:
        validate_video(synthetic_video(), "video/mp4", SMALL, CFG, VIDEO)
    assert exc.value.status == 422
    assert exc.value.detail == "The video has a variable frame rate."


def test_rejects_unreadable_timestamps(
    synthetic_video: SyntheticVideoFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    _failing_check(monkeypatch, InvalidVideoError("The frame timestamps could not be read."))
    with pytest.raises(InvalidVideo) as exc:
        validate_video(synthetic_video(), "video/mp4", SMALL, CFG, VIDEO)
    assert exc.value.status == 422
    assert exc.value.detail == "The frame timestamps could not be read."


def test_missing_ffprobe_is_not_the_fault_of_the_upload(
    synthetic_video: SyntheticVideoFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    _failing_check(monkeypatch, FfprobeMissingError("ffprobe was not found on PATH"))
    with pytest.raises(FfprobeMissingError):
        validate_video(synthetic_video(), "video/mp4", SMALL, CFG, VIDEO)
