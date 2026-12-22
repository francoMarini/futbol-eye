"""Download the part of each source video that the demo needs (imports ``httpx2``, ``ml`` extra).

Wikimedia answered 429 to unbounded requests from CI runners, so the file is asked for in byte
ranges, one at a time and with a pause between them. A refusal is final: trying again would only
add to the load that caused it.
"""

import time
from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path
from typing import BinaryIO

import httpx2

from futbol_eye.demo.catalog import SOURCE_SUFFIX, DemoClip

RANGE_BYTES = 50_000_000
PAUSE_S = 6.0
# The bit rate varies along the video, so the part to fetch is estimated from the segment's end
# plus a tail, with a margin on the share of the file and a fixed amount on top.
TAIL_S = 60.0
SHARE_MARGIN = 1.25
EXTRA_BYTES = 20_000_000
TIMEOUT_S = 60.0
USER_AGENT = "demo-source-fetch/1.0"
PART_SUFFIX = ".part"


class SourceFetchError(RuntimeError):
    """A source cannot be downloaded; the message names the clip and says why."""


def needed_bytes(clip: DemoClip, size: int) -> int:
    """How much of the start of a file of `size` bytes holds the clip's segment."""
    end_s = clip.start_s + clip.duration_s + TAIL_S
    share = min(1.0, end_s / clip.source_duration_s * SHARE_MARGIN)
    return min(size, int(size * share) + EXTRA_BYTES)


def _https_only(request: httpx2.Request) -> None:
    """Request hook, called for each redirect too."""
    if request.url.scheme != "https":
        raise httpx2.UnsupportedProtocol(f"{request.url} is not https", request=request)


class _PacedClient:
    """Pauses before each request of this module but the first.

    The requests that follow a redirect are made by `httpx2` and have no pause of their own.
    """

    def __init__(self, client: httpx2.Client, sleep: Callable[[float], None]) -> None:
        self._client = client
        self._sleep = sleep
        self._started = False

    def stream(
        self, method: str, url: str, headers: dict[str, str] | None = None
    ) -> AbstractContextManager[httpx2.Response]:
        if self._started:
            self._sleep(PAUSE_S)
        self._started = True
        return self._client.stream(method, url, headers=headers)


def _require_status(response: httpx2.Response, expected: int, what: str) -> None:
    if response.status_code != expected:
        raise SourceFetchError(
            f"the server answered {response.status_code} {response.reason_phrase} to {what}, "
            f"expected {expected}; stopped without trying again"
        )


def _file_size(client: _PacedClient, url: str) -> int:
    with client.stream("HEAD", url) as response:
        _require_status(response, httpx2.codes.OK, "the request for the file size")
        length = response.headers.get("Content-Length", "")
    if not length.isdecimal() or int(length) == 0:
        raise SourceFetchError(f"the server gave no usable file size (Content-Length {length!r})")
    return int(length)


def _append_range(client: _PacedClient, url: str, file: BinaryIO, last: int, size: int) -> None:
    """Append the bytes from the current end of `file` to `last`, included."""
    first = file.tell()
    # The body is checked before it is read: a server that ignores Range sends the whole file.
    with client.stream("GET", url, {"Range": f"bytes={first}-{last}"}) as response:
        _require_status(response, httpx2.codes.PARTIAL_CONTENT, f"the request for {first}-{last}")
        got = response.headers.get("Content-Range")
        expected = f"bytes {first}-{last}/{size}"
        if got != expected:
            raise SourceFetchError(f"the server sent Content-Range {got!r}, expected {expected!r}")
        for chunk in response.iter_raw():
            file.write(chunk)
    if file.tell() != last + 1:
        raise SourceFetchError(
            f"the server sent {file.tell() - first} bytes for the range {first}-{last}"
        )


def _fetch(client: _PacedClient, clip: DemoClip, target: Path) -> tuple[int, int]:
    """Write the needed part of the clip's source; return its size and that of the whole file."""
    part = target.with_name(target.name + PART_SUFFIX)
    try:
        size = _file_size(client, clip.download_url)
        needed = needed_bytes(clip, size)
        with part.open("wb") as file:
            while (first := file.tell()) < needed:
                last = min(first + RANGE_BYTES, needed) - 1
                _append_range(client, clip.download_url, file, last, size)
        part.replace(target)  # only a complete download gets the name of a source
    except httpx2.HTTPError as exc:
        raise SourceFetchError(f"clip {clip.slug}: {type(exc).__name__}: {exc}") from exc
    except SourceFetchError as exc:
        raise SourceFetchError(f"clip {clip.slug}: {exc}") from exc
    finally:
        part.unlink(missing_ok=True)
    return needed, size


def fetch_sources(
    clips: list[DemoClip],
    out: Path,
    on_clip: Callable[[str, int, int], None],
    *,
    transport: httpx2.BaseTransport | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Write `<slug>.webm` for each clip into `out`, which is created if needed.

    Each file is only the first part of the full video, enough for `render_demo` to cut the
    segment. The first failure stops the whole download. `on_clip` receives each clip's slug, the
    bytes written and the size of the full video.
    """
    out.mkdir(parents=True, exist_ok=True)
    with httpx2.Client(
        # identity: a compressed answer would not match the byte ranges.
        headers={"User-Agent": USER_AGENT, "Accept-Encoding": "identity"},
        timeout=TIMEOUT_S,
        follow_redirects=True,
        event_hooks={"request": [_https_only]},
        transport=transport,
    ) as http:
        client = _PacedClient(http, sleep)
        for clip in clips:
            written, size = _fetch(client, clip, out / f"{clip.slug}{SOURCE_SUFFIX}")
            on_clip(clip.slug, written, size)
