"""Upload validation: cheap checks first, decoding only for files that passed them."""

from __future__ import annotations

from pathlib import Path

from futbol_eye.config import ApiConfig, VideoConfig
from futbol_eye.domain.types import VideoInfo
from futbol_eye.io.frame_rate import VariableFrameRateError, check_constant_frame_rate
from futbol_eye.io.video import InvalidVideoError, probe

BYTES_PER_MIB = 1024 * 1024
# Fixed on purpose: the decoder's own message names the server-side upload path.
INVALID_VIDEO_DETAIL = "The file could not be read as a video."


class InputRejected(Exception):  # noqa: N818
    """An upload the service refuses; maps to an RFC 9457 problem response."""

    status: int = 422
    title: str = "Input rejected"

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


class UnsupportedMediaType(InputRejected):
    status = 415
    title = "Unsupported media type"


class PayloadTooLarge(InputRejected):
    status = 413
    title = "Upload too large"


class ClipTooLong(InputRejected):
    status = 422
    title = "Clip too long"


class ResolutionTooHigh(InputRejected):
    status = 422
    title = "Resolution too high"


class InvalidVideo(InputRejected):
    status = 422
    title = "Invalid video"


class VariableFrameRate(InputRejected):
    status = 422
    title = "Variable frame rate"


def validate_video(
    path: Path, content_type: str, size_bytes: int, cfg: ApiConfig, video_cfg: VideoConfig
) -> VideoInfo:
    """Check media type, size, decodability, duration, resolution and frame rate, in that order.

    `FfprobeMissingError` is let through, so a broken installation is a 500 and accepts nothing.
    """
    media_type = content_type.split(";", 1)[0].strip().lower()
    if media_type not in cfg.allowed_media_types:
        allowed = ", ".join(sorted(cfg.allowed_media_types))
        raise UnsupportedMediaType(f"'{media_type}' is not accepted; upload one of: {allowed}.")
    limit_bytes = cfg.max_upload_mb * BYTES_PER_MIB
    if size_bytes > limit_bytes:
        raise PayloadTooLarge(
            f"The upload is {size_bytes / BYTES_PER_MIB:.1f} MiB; the limit is "
            f"{cfg.max_upload_mb} MiB."
        )
    try:
        info = probe(path)
    except InvalidVideoError as exc:
        raise InvalidVideo(INVALID_VIDEO_DETAIL) from exc
    if info.duration_s > cfg.max_clip_s:
        raise ClipTooLong(
            f"The clip lasts {info.duration_s:.1f} s; the limit is {cfg.max_clip_s} s."
        )
    if min(info.width, info.height) > cfg.max_input_height:
        raise ResolutionTooHigh(
            f"The video is {info.width}x{info.height}; its short side may be at most "
            f"{cfg.max_input_height} px."
        )
    try:
        check_constant_frame_rate(path, info.fps, video_cfg)
    except VariableFrameRateError as exc:
        raise VariableFrameRate(str(exc)) from exc
    except InvalidVideoError as exc:  # like the message above, this one names no path
        raise InvalidVideo(str(exc)) from exc
    return info
